import json

import numpy as np
import pandas as pd
import pytest

from mini_bot import data
from mini_bot.backtest import run_backtest
from mini_bot.bot import Bot, Config
from mini_bot.brain import Settings, decide, expected_value
from mini_bot.broker import PaperBroker
from mini_bot.engine import build, simulate
from mini_bot.indicators import FEATURE_COLUMNS, TF_MS, features
from mini_bot.model import Barrier, labels, quality, walk_forward
from mini_bot.news import Headline, Mood, mood_for, parse_rss, score_text

H = TF_MS["1h"]
T0 = 1_600_000_000_000 - (1_600_000_000_000 % TF_MS["1d"])


def candles(n=6000, ar=0.0, vol=0.006, seed=0, step=H):
    """ar = 0 -> pure random walk (no edge). ar > 0 -> moves tend to continue (a real, learnable pattern)."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    e = rng.normal(0, vol, n)
    for i in range(1, n):
        r[i] = ar * r[i - 1] + e[i]
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    w = np.abs(rng.normal(0, vol / 3, n)) * c
    return pd.DataFrame({"ts": T0 + np.arange(n) * step, "open": o, "high": np.maximum(o, c) + w,
                         "low": np.minimum(o, c) - w, "close": c, "volume": rng.uniform(1, 2, n)})


def trending(n=6000, drift=0.0015, vol=0.006, seed=2, flip=0.005):
    """Trends that last a few hundred candles, then flip at random: a real, learnable pattern."""
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    cur = 1
    for i in range(n):
        if rng.random() < flip:
            cur = -cur
        d[i] = cur * drift
    df = candles(n, 0, vol, seed)
    r = np.log(df["close"]).diff().fillna(0).to_numpy() + d
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    w = np.abs(rng.normal(0, vol / 3, n)) * c
    return df.assign(open=o, high=np.maximum(o, c) + w, low=np.minimum(o, c) - w, close=c)


# ------------------------------------------------------------------------------------------------ no peeking
def test_indicators_never_use_future_candles():
    df = candles(1500)
    htf = data.resample(df, "4h")
    full = features(df, "1h", htf)
    k = 1200
    cut = features(df.iloc[:k], "1h", htf[htf["ts"] + TF_MS["4h"] <= df["ts"].iat[k - 1] + H])
    a, b = full.loc[k - 1, FEATURE_COLUMNS], cut.loc[k - 1, FEATURE_COLUMNS]
    pd.testing.assert_series_equal(a, b, check_names=False, rtol=1e-9)


def test_model_shows_no_skill_on_pure_noise():
    f = build(candles(6000, ar=0.0, seed=1), "1h", None)
    y = labels(f, Barrier())
    p = walk_forward(f, y, Barrier(), step=500)
    q = quality(p["p_long"], y["y_long"], 0.43)
    assert 0.44 < q["auc"] < 0.56, q        # high skill here would mean it is cheating


def test_model_learns_a_real_pattern():
    f = build(trending(6000, seed=2), "1h", None)
    y = labels(f, Barrier())
    p = walk_forward(f, y, Barrier(), step=500)
    q = quality(p["p_long"], y["y_long"], 0.43)
    assert q["auc"] > 0.6, q
    assert q["picked_hit_rate"] > q["base_rate"] + 0.05, q


# ------------------------------------------------------------------------------------------------ labels & trades
def flat(n, price=100.0):
    return pd.DataFrame({"ts": T0 + np.arange(n) * H, "open": price, "high": price + 0.5, "low": price - 0.5,
                         "close": price, "atr": 1.0})


def test_label_target_before_stop():
    f = flat(10)
    f.loc[3, "high"] = 103.5        # long target = 100 + 2*1.5 = 103
    y = labels(f, Barrier(sl_atr=1.5, rr=2, horizon=5))
    assert y["y_long"].iat[0] == 1 and y["y_short"].iat[0] == 0


def test_label_same_candle_counts_as_loss():
    f = flat(10)
    f.loc[2, ["high", "low"]] = [104, 98]
    y = labels(f, Barrier(sl_atr=1.5, rr=2, horizon=5))
    assert y["y_long"].iat[0] == 0


def test_simulate_stop_target_time_and_costs():
    s = Settings(fee_pct=0, slippage_pct=0, horizon=3)
    f = flat(12)
    f.loc[2, "high"] = 103.5                    # trade 1: target
    f.loc[5, "low"] = 98.0                      # trade 2 (entered at 4): stop
    sides = np.zeros(12)
    sides[[0, 4, 7]] = 1                        # trade 3 (entered at 7): nothing happens -> time exit at 10
    t = simulate(f, sides, s)
    assert [x["reason"] for x in t] == ["target", "stop", "time"]
    assert [round(x["R"], 3) for x in t] == [2.0, -1.0, 0.0]
    t2 = simulate(f, sides, Settings(fee_pct=0.1, slippage_pct=0, horizon=3))
    assert t2[0]["R"] < 2.0


# ------------------------------------------------------------------------------------------------ decision
def row(vote=0.5, regime="trending"):
    r = {"close": 100.0, "atr": 1.0, "vote": vote, "regime": regime}
    r.update({f"vote_{e}": 0.0 for e in ["trend", "breakout", "reversion", "momentum", "structure", "flow"]})
    return pd.Series(r)


def test_expected_value_math():
    assert expected_value(0.5, 2.0, 0.0) == pytest.approx(0.5)
    assert expected_value(1 / 3, 2.0, 0.0) == pytest.approx(0.0)


def test_decide_buy_with_levels():
    d = decide(row(0.5), 0.55, 0.2, Settings())
    assert d.action == "BUY" and d.stop == pytest.approx(98.5) and d.target == pytest.approx(103.0)


def test_decide_waits_when_experts_disagree_or_odds_are_poor_or_news_is_bad():
    assert decide(row(-0.3), 0.55, 0.2, Settings()).action == "WAIT"
    assert decide(row(0.5), 0.35, 0.2, Settings()).action == "WAIT"
    assert decide(row(0.5, "wild"), 0.55, 0.2, Settings()).action == "WAIT"
    assert decide(row(0.5), 0.55, 0.2, Settings(), Mood(score=-0.6)).action == "WAIT"
    assert decide(row(0.5), 0.55, 0.2, Settings(), Mood(event_risk=True)).action == "WAIT"
    assert decide(row(-0.5), 0.2, 0.6, Settings(allow_short=False)).action == "WAIT"


def test_skill_gate_blocks_unproven_models():
    assert decide(row(0.5), 0.55, 0.2, Settings(), None, 0.52, 0.6).action == "WAIT"        # buy side unproven
    assert decide(row(0.5), 0.55, 0.2, Settings(), None, float("nan"), 0.6).action == "WAIT"
    assert decide(row(0.5), 0.55, 0.2, Settings(), None, 0.62, 0.40).action == "BUY"


# ------------------------------------------------------------------------------------------------ news
RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Bitcoin surges to record high as ETF inflows jump</title><pubDate>Sat, 19 Dec 2026 08:00:00 +0000</pubDate></item>
<item><title>Major exchange hacked, withdrawals halted</title><pubDate>Sat, 19 Dec 2026 07:00:00 +0000</pubDate></item>
<item><title>Cooking tips for the weekend</title><pubDate>Sat, 19 Dec 2026 06:00:00 +0000</pubDate></item>
</channel></rss>"""


def test_news_parsing_and_scoring():
    hl = parse_rss(RSS, "test")
    assert len(hl) == 3
    assert score_text(hl[0].title) > 0 and score_text(hl[1].title) < 0
    assert score_text("Bitcoin dropship unrelated") == 0           # 'drop' inside another word doesn't count
    m = mood_for("BTC/USDT", hl, now=hl[0].ts + 3600)
    assert m.event_risk and m.relevant == 2                        # BTC headline + exchange hack (market-wide)
    m2 = mood_for("BTC/USDT", [Headline("Crypto market crash deepens, bitcoin plunges", hl[0].ts, "x")], now=hl[0].ts)
    assert m2.score < -0.35 and m2.label == "negative"


# ------------------------------------------------------------------------------------------------ backtest
def test_backtest_runs_and_compares_against_baselines():
    df = trending(5000, seed=4)
    res = run_backtest(df, "1h", data.resample(df, "4h"), None, Settings(), step=500)
    assert res["mini_bot"]["trades"] > 0
    assert "experts_only" in res and "buy_and_hold_pct" in res


# ------------------------------------------------------------------------------------------------ the live bot
class FakeExchange:
    rateLimit = 0

    def __init__(self, base):
        self.frames = {"1h": base, "4h": data.resample(base, "4h"), "1d": data.resample(base, "1d")}
        self.now = int(base["ts"].iat[0])

    def milliseconds(self):
        return self.now

    def fetch_ohlcv(self, symbol, tf, since=None, limit=500):
        df = self.frames[tf]
        df = df[df["ts"] <= self.now]
        if since is not None:
            df = df[df["ts"] >= since].head(limit)
        else:
            df = df.tail(limit)
        return df.values.tolist()

    def fetch_ticker(self, symbol):
        df = self.frames["1h"]
        return {"last": float(df[df["ts"] + H <= self.now]["close"].iat[-1])}


def make_bot(tmp_path, base, start_hours=3000, **cfg):
    ex = FakeExchange(base)
    ex.now = int(base["ts"].iat[0]) + start_hours * H
    c = Config(symbols=["BTC/USDT"], timeframes=["1h"], max_daily_loss_pct=50, history_days={"1h": 120},
               settings={"min_ev": 0.05}, **cfg)
    empty_fng = lambda: pd.DataFrame(columns=["ts", "value"])
    bot = Bot(c, ex, PaperBroker(ex, 1000), str(tmp_path), headline_source=lambda: [], fng_source=empty_fng)
    return bot, ex


def walk(bot, ex, hours, until=None):
    for _ in range(hours * 4):
        ex.now += 15 * 60_000
        out = bot.cycle()
        if until and until(bot):
            return out
    return None


def test_config_rejects_fast_timeframes(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"timeframes": ["1m"]}))
    with pytest.raises(ValueError):
        Config.load(str(p))


def test_paper_bot_trades_end_to_end(tmp_path):
    bot, ex = make_bot(tmp_path, trending(4500, seed=5))
    walk(bot, ex, 1200)
    rows = pd.read_csv(tmp_path / "trades.csv")
    assert len(rows) >= 3
    assert set(rows["reason"]) <= {"stop", "target", "time_limit"}
    # Stops are filled at the market price once seen. This fake exchange only moves once an hour, so a stop can be
    # overshot; real exchanges tick every second, and futures keep the stop on the exchange itself.
    assert (rows["R"] > -2.0).all()
    assert rows.loc[rows["reason"] == "stop", "R"].mean() > -1.4
    assert bot.broker.balance != 1000


def test_stop_file_blocks_new_trades(tmp_path):
    bot, ex = make_bot(tmp_path, trending(4500, seed=5))
    (tmp_path / "STOP").write_text("")
    walk(bot, ex, 400)
    assert not (tmp_path / "trades.csv").exists() and bot.state["positions"] == {}


def test_closeall_and_restart(tmp_path):
    bot, ex = make_bot(tmp_path, trending(4500, seed=5))
    walk(bot, ex, 1200, until=lambda b: bool(b.state["positions"]))
    assert bot.state["positions"], "expected an open position"
    bot2 = Bot(bot.cfg, ex, PaperBroker(ex, 1000), str(tmp_path), headline_source=lambda: [],
               fng_source=lambda: pd.DataFrame(columns=["ts", "value"]))
    assert bot2.state["positions"].keys() == bot.state["positions"].keys()     # restart remembers the trade
    (tmp_path / "CLOSEALL").write_text("")
    assert bot2.cycle() == "exit" and bot2.state["positions"] == {}
