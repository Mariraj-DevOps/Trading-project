import json
import os

import numpy as np
import pandas as pd
import pytest

from mari_bot import data
from mari_bot.backtest import backtest_frames
from mari_bot.bot import Bot, Config
from mari_bot.broker import PaperBroker
from mari_bot.strategy import TF_MS, Params, Trade, adx, htf_bias, manage, prepare, run, true_range

H = TF_MS["1h"]
T0 = 1_700_000_000_000 - (1_700_000_000_000 % TF_MS["1d"])


def make_15m(n=12000, drift=0.0006, seed=1):
    """Trending market with regular pullbacks, built on 15m candles."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    logp = drift * i + 0.03 * np.sin(i / 50) + np.cumsum(rng.normal(0, 0.0015, n))
    close = 100 * np.exp(logp)
    open_ = np.concatenate([[close[0]], close[:-1]])
    wick = np.abs(rng.normal(0, 0.002, n)) * close
    return pd.DataFrame({"ts": T0 + i * TF_MS["15m"], "open": open_, "high": np.maximum(open_, close) + wick,
                         "low": np.minimum(open_, close) - wick, "close": close, "volume": 1.0})


class FakeExchange:
    """Serves candles up to a movable 'now', like a real exchange (the last candle may still be forming)."""
    rateLimit = 0

    def __init__(self, base15):
        self.frames = {"15m": base15}
        for tf in ("1h", "4h", "1d"):
            self.frames[tf] = data.resample(base15, tf)
        self.now = int(base15["ts"].iloc[0])

    def milliseconds(self):
        return self.now

    def fetch_ohlcv(self, symbol, tf, since=None, limit=500):
        df = self.frames[tf]
        df = df[df["ts"] <= self.now]
        if since is not None:
            df = df[df["ts"] >= since]
        return df.tail(limit).values.tolist()

    def fetch_ticker(self, symbol):
        df = self.frames["15m"]
        return {"last": float(df[df["ts"] + TF_MS["15m"] <= self.now]["close"].iloc[-1])}


def prepared_1h(base, p=None):
    p = p or Params()
    ltf, htf = data.resample(base, "1h"), data.resample(base, "4h")
    return prepare(ltf, p, htf_bias(ltf, "1h", htf, "4h", p.htf_ema)), p


# ------------------------------------------------------------------------------------------------ strategy
def test_indicators_are_sane():
    df = data.resample(make_15m(), "1h")
    a = adx(df, 14)
    assert (true_range(df) >= 0).all()
    assert a.between(0, 100).all()


def test_uptrend_takes_only_longs_with_correct_levels():
    prep, p = prepared_1h(make_15m(drift=0.0002, seed=5))
    trades = run(prep, p).closed
    assert len(trades) >= 10
    for t in trades:
        assert t.side == 1 and t.risk > 0
        assert t.entry - t.risk < t.entry < t.t1 < t.t2 < t.t3     # initial stop below entry, targets above


def test_downtrend_takes_only_shorts():
    prep, p = prepared_1h(make_15m(drift=-0.0002, seed=3))
    trades = run(prep, p).closed
    assert len(trades) >= 5
    assert all(t.side == -1 and t.entry + t.risk > t.entry > t.t1 > t.t2 for t in trades)


def test_pullback_low_does_not_go_stale_during_a_long_trade():
    # steep trend: the first trade runs for a long time; later setups must still be taken
    prep, p = prepared_1h(make_15m(drift=0.0006))
    assert len(run(prep, p).closed) >= 3


def test_no_shorts_when_disabled():
    p = Params(allow_short=False)
    prep, _ = prepared_1h(make_15m(drift=-0.0002, seed=3), p)
    assert run(prep, p).closed == []


def bar(**kw):
    b = {"high": 0, "low": 0, "close": 0, "atr": 1.0, "up": True, "dn": False}
    b.update(kw)
    return b


def test_stop_is_checked_before_targets():
    t = Trade(1, entry=100, stop=95, risk=5, t1=105, t2=110, t3=115, entry_ts=0)
    px, reason, _ = manage(t, bar(high=111, low=94, close=100), Params())
    assert (px, reason) == (95, "stop")


def test_tp1_moves_stop_to_entry_then_trails_and_never_loosens():
    p = Params(trail_mult=3.0)
    t = Trade(1, entry=100, stop=95, risk=5, t1=105, t2=110, t3=115, entry_ts=0)
    px, _, ev = manage(t, bar(high=106, low=101, close=102, atr=1.0), p)
    assert px is None and ev == ["tp1"] and t.stop == 100          # close-3*atr = 99 < entry, so break-even holds
    manage(t, bar(high=112, low=108, close=111, atr=1.0), p)
    assert t.stop == 108                                            # trailed up
    manage(t, bar(high=110, low=108.5, close=109, atr=1.0), p)
    assert t.stop == 108                                            # never moves back down
    px, reason, _ = manage(t, bar(high=109, low=107, close=107.5), p)
    assert (px, reason) == (108, "trailing_stop")


def test_trend_flip_exits_at_close():
    t = Trade(1, entry=100, stop=95, risk=5, t1=105, t2=110, t3=115, entry_ts=0)
    px, reason, _ = manage(t, bar(high=101, low=99, close=100.5, up=False, dn=True), Params())
    assert (px, reason) == (100.5, "trend_flip")


def test_htf_bias_uses_only_closed_htf_candles():
    ltf = pd.DataFrame({"ts": [T0 + k * H for k in range(8)]})
    # 4h candles: first one closes at T0+4h. Make the ema/close sign flip on the 2nd 4h candle.
    htf = pd.DataFrame({"ts": [T0 - 4 * H, T0, T0 + 4 * H], "close": [100.0, 100.0, 50.0]})
    b = htf_bias(ltf, "1h", htf, "4h", ema_len=2)
    # 1h candles closing at T0+1h..T0+3h must still see the 4h candle that closed at T0 (flat -> 0),
    # the 1h candle closing exactly at T0+4h sees the T0 candle; the drop to 50 is only visible from T0+8h.
    assert list(b[:7]) == [0.0] * 7
    assert b[7] == -1.0


def test_backtest_reports_stats():
    base = make_15m()
    res, _ = backtest_frames(data.resample(base, "1h"), "1h", data.resample(base, "4h"), Params())
    assert res["trades"] > 0 and 0 <= res["win_rate_pct"] <= 100 and res["max_drawdown_pct"] >= 0


# ------------------------------------------------------------------------------------------------ bot loop
def test_config_rejects_fast_timeframes(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"timeframes": ["1m"]}))
    with pytest.raises(ValueError):
        Config.load(str(path))


def walk(bot, ex, hours, step_min=15):
    for _ in range(hours * 60 // step_min):
        ex.now += step_min * 60_000
        bot.cycle()


def test_paper_bot_trades_end_to_end(tmp_path):
    base = make_15m()
    ex = FakeExchange(base)
    ex.now = int(base["ts"].iloc[0]) + 900 * H           # enough history for the 200 EMA + 4h bias
    cfg = Config(symbols=["BTC/USDT"], timeframes=["1h"], paper_start_equity=1000, max_daily_loss_pct=50)
    broker = PaperBroker(ex, 1000, fee_pct=0.05)
    bot = Bot(cfg, ex, broker, str(tmp_path))
    walk(bot, ex, hours=1800)

    journal = tmp_path / "trades.csv"
    assert journal.exists(), "the bot never closed a trade"
    rows = pd.read_csv(journal)
    assert len(rows) >= 2
    assert set(rows["side"]) == {"long"}
    assert broker.balance != 1000
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["broker"]["balance"] == pytest.approx(broker.balance)
    # risk per trade ≈ 1% of equity: a full stop-out should lose about 1R ≈ 10 on a 1000 account (+fees)
    losers = rows[rows["reason"] == "stop"]
    if len(losers):
        assert (losers["R"] > -1.6).all()


def test_stop_file_blocks_new_trades(tmp_path):
    base = make_15m()
    ex = FakeExchange(base)
    ex.now = int(base["ts"].iloc[0]) + 900 * H
    (tmp_path / "STOP").write_text("")
    bot = Bot(Config(symbols=["BTC/USDT"], timeframes=["1h"]), ex, PaperBroker(ex, 1000), str(tmp_path))
    walk(bot, ex, hours=600)
    assert not (tmp_path / "trades.csv").exists()
    assert bot.state["positions"] == {}


def test_closeall_file_closes_positions_and_stops(tmp_path):
    base = make_15m()
    ex = FakeExchange(base)
    ex.now = int(base["ts"].iloc[0]) + 900 * H
    bot = Bot(Config(symbols=["BTC/USDT"], timeframes=["1h"]), ex, PaperBroker(ex, 1000), str(tmp_path))
    for _ in range(1800 * 4):
        ex.now += 15 * 60_000
        bot.cycle()
        if bot.state["positions"]:
            break
    assert bot.state["positions"], "expected an open position to test CLOSEALL"
    (tmp_path / "CLOSEALL").write_text("")
    assert bot.cycle() == "exit"
    assert bot.state["positions"] == {}


def test_restart_keeps_open_position(tmp_path):
    base = make_15m()
    ex = FakeExchange(base)
    ex.now = int(base["ts"].iloc[0]) + 900 * H
    cfg = Config(symbols=["BTC/USDT"], timeframes=["1h"])
    bot = Bot(cfg, ex, PaperBroker(ex, 1000), str(tmp_path))
    for _ in range(1800 * 4):
        ex.now += 15 * 60_000
        bot.cycle()
        if bot.state["positions"]:
            break
    bot2 = Bot(cfg, ex, PaperBroker(ex, 1000), str(tmp_path))
    assert bot2.state["positions"].keys() == bot.state["positions"].keys()
    assert bot2.broker.open_pos.keys() == bot.broker.open_pos.keys()
