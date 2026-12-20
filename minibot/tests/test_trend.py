import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from mini_bot import mt5 as mt5mod
from mini_bot import sources
from mini_bot.trend import Market, TrendSettings, backtest, plan, signals, size, trail
from mini_bot.trend_bot import TrendBot, TrendConfig

DAY = 86_400_000
T0 = 1_500_000_000_000 // DAY * DAY


def daily(n, drift=0.0, vol=0.01, seed=0, start=100.0, regimes=False):
    rng = np.random.default_rng(seed)
    mu = np.full(n, drift)
    if regimes:                                  # long up / down / flat stretches, like real trends
        mu = np.repeat(rng.choice([-0.004, 0.0, 0.004], size=n // 120 + 1), 120)[:n]
    r = mu + rng.normal(0, vol, n)
    c = start * np.exp(np.cumsum(r))
    o = np.concatenate([[start], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame({"ts": T0 + np.arange(n) * DAY, "open": o, "high": h, "low": l, "close": c, "volume": 1.0})


def mk(names, group="fx"):
    return {n: Market(n, group, 0.01, 0.0) for n in names}


def test_signals_never_use_the_future():
    df = daily(800, seed=1, regimes=True)
    s = TrendSettings()
    full, part = signals(df, s), signals(df.iloc[:600], s)
    cols = ["score", "trend_ma", "atr", "long_ok", "short_ok"]
    pd.testing.assert_frame_equal(full[cols].iloc[:600], part[cols])


def test_trailing_stop_only_moves_in_the_trade_direction():
    s = TrendSettings()
    pos = {"side": 1, "stop": 90.0, "best": 100.0}
    assert trail(pos, {"close": 110.0, "atr": 2.0}, s) == 104.0
    pos["stop"] = 104.0
    assert trail(pos, {"close": 95.0, "atr": 2.0}, s) == 104.0          # price fell: the stop stays
    short = {"side": -1, "stop": 110.0, "best": 100.0}
    assert trail(short, {"close": 90.0, "atr": 2.0}, s) == 96.0


def test_equal_risk_sizing_and_cap():
    s = TrendSettings(risk_pct=1.0, stop_atr=3.0, max_notional=2.0)
    assert np.isclose(size(10_000, 100.0, 1.0, s), 100 / 3)           # 1% of 10k = 100 at a 3-point stop
    assert size(10_000, 100.0, 0.001, s) == 200                       # capped at 2× the account


def test_plan_respects_slots_and_groups():
    s = TrendSettings(max_positions=3, max_per_group=1)
    m = {"A": Market("A", "crypto"), "B": Market("B", "crypto"), "C": Market("C", "fx"), "D": Market("D", "metals")}
    row = lambda sc, up=True: {"score": sc, "atr": 1.0, "long_ok": up, "short_ok": not up}
    out = plan({"A": row(0.9), "B": row(0.8), "C": row(-0.5, False), "D": row(0.4)}, {}, m, s)
    assert [n for n, _, _ in out] == ["A", "C", "D"]                  # B: crypto already has one
    assert dict((n, side) for n, side, _ in out)["C"] == -1


def test_backtest_finds_nothing_in_noise_but_rides_real_trends():
    s = TrendSettings()
    noise = {f"N{i}": daily(2000, seed=10 + i) for i in range(4)}
    r = backtest(noise, mk(noise), s)
    assert r["trades"] > 20 and abs(r["avg_R"]) < 0.25
    trends = {f"T{i}": daily(2000, seed=20 + i, regimes=True) for i in range(4)}
    r2 = backtest(trends, mk(trends), s)
    assert r2["avg_R"] > 0.3 and r2["cagr_pct"] > 0


def test_backtest_costs_and_swaps_reduce_results():
    trends = {f"T{i}": daily(1500, seed=30 + i, regimes=True) for i in range(3)}
    cheap = backtest(trends, mk(trends), TrendSettings())
    dear = backtest(trends, {n: Market(n, "fx", 0.2, 20.0) for n in trends}, TrendSettings())
    assert dear["final_equity"] < cheap["final_equity"]


def make_trend_bot(tmp_path, frames, **cfg):
    c = TrendConfig(markets=[{"name": n, "group": "fx", "cost_pct": 0.01, "swap_pct_year": 0.0} for n in frames],
                    mode="paper", data_source="csv", **cfg)
    view = {"upto": 400}
    bot = TrendBot(c, str(tmp_path), loader=lambda: {n: f.iloc[: view["upto"]] for n, f in frames.items()})
    return bot, view


def run_days(bot, view, days, frames):
    for _ in range(days):
        view["upto"] += 1
        ts = int(next(iter(frames.values()))["ts"].iat[view["upto"] - 1])
        if bot.cycle(now_ms=ts + DAY + 3_600_000) == "exit":
            return "exit"
    return None


def test_paper_trend_bot_trades_and_journals(tmp_path):
    frames = {f"T{i}": daily(1600, seed=40 + i, regimes=True) for i in range(3)}
    bot, view = make_trend_bot(tmp_path, frames)
    run_days(bot, view, 1100, frames)
    rows = pd.read_csv(tmp_path / "trend_trades.csv")
    assert len(rows) >= 5 and set(rows["reason"]) <= {"stop", "trend_faded"}
    assert (rows["R"] > -1.6).all()                                   # gaps can overshoot a stop a little
    assert bot.broker.equity() != 10_000
    state = json.loads((tmp_path / "trend_state.json").read_text())
    assert set(state["last_bar"]) == set(frames)


def test_trend_bot_ignores_stale_data_and_respects_stop_file(tmp_path):
    frames = {"T0": daily(900, seed=50, regimes=True)}
    bot, view = make_trend_bot(tmp_path, frames)
    (tmp_path / "STOP").write_text("")
    run_days(bot, view, 400, frames)
    assert bot.state["positions"] == {}
    (tmp_path / "STOP").unlink()
    view["upto"] += 1
    bot.cycle(now_ms=int(frames["T0"]["ts"].iat[view["upto"] - 1]) + 30 * DAY)   # data is a month old
    assert bot.state["positions"] == {}


def test_trend_bot_closeall_and_restart(tmp_path):
    frames = {f"T{i}": daily(1600, seed=60 + i, regimes=True) for i in range(3)}
    bot, view = make_trend_bot(tmp_path, frames)
    for _ in range(1100):
        run_days(bot, view, 1, frames)
        if bot.state["positions"]:
            break
    assert bot.state["positions"]
    bot2 = TrendBot(bot.cfg, str(tmp_path), loader=bot.loader)
    assert bot2.state["positions"].keys() == bot.state["positions"].keys()
    assert np.isclose(bot2.broker.equity(), bot.broker.equity())
    (tmp_path / "CLOSEALL").write_text("")
    assert bot2.cycle() == "exit" and bot2.state["positions"] == {}


class FakeMT5:
    TIMEFRAME_D1, ORDER_TYPE_BUY, ORDER_TYPE_SELL, POSITION_TYPE_BUY = 16408, 0, 1, 0
    TRADE_ACTION_DEAL, TRADE_ACTION_SLTP, TRADE_RETCODE_DONE = 1, 6, 10009
    ORDER_TIME_GTC, ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 0, 1, 2

    def __init__(self):
        self.sent, self.positions = [], []

    def symbol_select(self, s, on):
        return True

    def symbol_info(self, s):        # gold-like: 1 lot = 100 oz, tick 0.01 = $1
        return SimpleNamespace(trade_tick_size=0.01, trade_tick_value=1.0, volume_step=0.01, volume_min=0.01,
                               volume_max=50.0, digits=2, filling_mode=2)

    def symbol_info_tick(self, s):
        return SimpleNamespace(bid=2000.0, ask=2000.3)

    def account_info(self):
        return SimpleNamespace(equity=10_000.0, margin_free=10_000.0)

    def order_calc_margin(self, kind, s, vol, price):
        return 2000.0                   # 1 lot needs $2000 margin

    def order_send(self, req):
        self.sent.append(req)
        if req["action"] == self.TRADE_ACTION_DEAL and "position" not in req:
            self.positions.append(SimpleNamespace(ticket=77, magic=req["magic"], type=req["type"], volume=req["volume"],
                                                  symbol=req["symbol"]))
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, price=req.get("price", 0), order=77, comment="done")

    def positions_get(self, symbol=None):
        return tuple(self.positions)

    def copy_rates_from_pos(self, s, tf, start, n):
        df = daily(50)
        return np.array(list(zip(df["ts"] // 1000, df["open"], df["high"], df["low"], df["close"], df["volume"])),
                        dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
                               ("tick_volume", "f8")])

    def last_error(self):
        return (0, "ok")


def test_mt5_sizes_by_money_risk_and_puts_the_stop_on_the_server():
    fake = FakeMT5()
    mt5mod.use(fake)
    try:
        b = mt5mod.MT5Broker()
        lots = b.lots_for("XAUUSD", 75.0, 30.0, 1)          # $75 risk, $30 stop: 1 lot loses $3000 → 0.025 → 0.02
        assert lots == 0.02
        assert b.lots_for("XAUUSD", 1e9, 30.0, 1) == 2.5    # capped by half the free margin
        fill = b.open("XAUUSD", 1, lots, 1970.0)
        req = fake.sent[-1]
        assert req["sl"] == 1970.0 and req["magic"] == mt5mod.MAGIC and req["type_filling"] == fake.ORDER_FILLING_IOC
        assert fill["ticket"] == 77
        b.move_stop("XAUUSD", 77, 1985.5)
        assert fake.sent[-1]["action"] == fake.TRADE_ACTION_SLTP and fake.sent[-1]["sl"] == 1985.5
        b.close("XAUUSD", 77)
        assert fake.sent[-1]["type"] == fake.ORDER_TYPE_SELL and fake.sent[-1]["position"] == 77
        d = mt5mod.daily("XAUUSD", 50)
        assert len(d) == 50 and d["ts"].iat[0] == T0
    finally:
        mt5mod.use(None)


def test_csv_source(tmp_path):
    df = daily(30)
    out = pd.DataFrame({"date": pd.to_datetime(df["ts"], unit="ms").dt.strftime("%Y-%m-%d"), "Open": df["open"],
                        "High": df["high"], "Low": df["low"], "Close": df["close"]})
    out.to_csv(tmp_path / "XAUUSD.csv", index=False)
    got = sources.load_daily("csv", {"XAUUSD": Market("XAUUSD", "metals")}, 1, {"csv_folder": str(tmp_path)})
    assert len(got["XAUUSD"]) == 30 and got["XAUUSD"]["ts"].iat[0] == T0


def test_close_based_stops_ignore_bad_intraday_ticks():
    df = daily(1200, seed=70, regimes=True)
    spiky = df.copy()
    spiky.loc[::17, "low"] = spiky.loc[::17, "close"] * 0.85          # fake 15% wicks every 17 days
    m = {"X": Market("X", "fx", 0.01, 0.0)}
    intraday = backtest({"X": spiky}, m, TrendSettings())
    on_close = backtest({"X": spiky}, m, TrendSettings(stop_on_close=True))
    assert intraday["final_equity"] < on_close["final_equity"]       # fake wicks no longer stop us out
    assert on_close["trades"] < intraday["trades"]


def test_cash_account_never_exceeds_its_money(tmp_path):
    frames = {f"T{i}": daily(1400, seed=80 + i, vol=0.004, regimes=True) for i in range(5)}   # calm → big sizes
    c = TrendConfig(markets=[{"name": n, "group": f"g{n}", "lot": 1} for n in frames], mode="alerts",
                    data_source="csv", currency="₹", trend={"max_total_notional": 1.0, "max_notional": 1.0,
                                                           "allow_short": False, "stop_on_close": True, "max_per_group": 1})
    view = {"upto": 400}
    bot = TrendBot(c, str(tmp_path), loader=lambda: {n: f.iloc[: view["upto"]] for n, f in frames.items()})
    worst = 0.0
    for _ in range(900):
        run_days(bot, view, 1, frames)
        b = bot.broker
        used = sum(p["lots"] * b.marks.get(n, p["price"]) for n, p in b.pos.items())
        worst = max(worst, used / b.equity())
        assert all(float(p["lots"]).is_integer() for p in b.pos.values())
    assert 0.5 < worst <= 1.05                                          # fully used at times, never borrowed
    text = (tmp_path / "trend_orders.txt").read_text(encoding="utf-8")
    assert "BUY" in text and "₹" in text and "judged on the daily close" in text
    assert "SELL" in text
    assert "Open positions" in bot.status() or "No open positions" in bot.status()


def test_dashboard_reads_what_the_bot_writes(tmp_path):
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from mini_bot import dashboard

    frames = {f"T{i}": daily(1400, seed=90 + i, regimes=True) for i in range(3)}
    c = TrendConfig(markets=[{"name": n, "group": f"g{n}"} for n in frames], mode="alerts", data_source="csv",
                    currency="₹", trend={"allow_short": False, "stop_on_close": True})
    view = {"upto": 400}
    bot = TrendBot(c, str(tmp_path), loader=lambda: {n: f.iloc[: view["upto"]] for n, f in frames.items()})
    run_days(bot, view, 600, frames)
    snap = dashboard.snapshot(str(tmp_path))
    v = snap["view"]
    assert v["currency"] == "₹" and len(v["markets"]) == 3
    assert all(len(m["closes"]) == len(m["ma"]) == len(m["dates"]) for m in v["markets"])
    assert {p["name"] for p in v["positions"]} == set(bot.state["positions"])
    assert len(v["equity_log"]) >= 1 and snap["orders"] and snap["trades"]
    assert all("pnl" in t for t in snap["trades"])

    srv = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert "Trend Portfolio" in urllib.request.urlopen(base + "/").read().decode()
        assert json.loads(urllib.request.urlopen(base + "/api/view").read())["view"]["mode"] == "alerts"
    finally:
        srv.shutdown()


def test_trim_cuts_a_winner_back_to_its_cap(tmp_path):
    from mini_bot.trend import trim_units
    s = TrendSettings(trim_above=0.2, trim_band=0.05)
    assert trim_units(10, 100, 10_000, s) == 0                       # 10% of the account: fine
    assert trim_units(24, 100, 10_000, s) == 0                       # 24%: inside the band, no tiny trade
    assert abs(trim_units(30, 100, 10_000, s) - 10) < 1e-9           # 30% → back to 20%
    assert trim_units(30, 100, 10_000, s, lot=4) == 8                # whole lots only, rounded down
    assert trim_units(30, 100, 10_000, TrendSettings()) == 0         # off by default

    frames = {f"T{i}": daily(1600, seed=40 + i, regimes=True) for i in range(3)}
    m = mk(frames)
    off = backtest(frames, m, TrendSettings())
    on = backtest(frames, m, TrendSettings(trim_above=0.1, trim_band=0.02))
    assert any(t["trimmed"] for t in on["_trades"]) and not any(t["trimmed"] for t in off["_trades"])
    assert on["cagr_pct"] != off["cagr_pct"]

    bot, view = make_trend_bot(tmp_path, frames, trend={"trim_above": 0.1, "trim_band": 0.02})
    trimmed = []
    bot.notify.send = trimmed.append
    for _ in range(900):
        if run_days(bot, view, 1, frames) == "exit":
            break
        eq = bot.broker.equity()
        for n, p in bot.broker.pos.items():
            if n in bot.state["positions"] and bot.state["last_bar"].get(n) == int(frames[n]["ts"].iat[view["upto"] - 1]):
                assert p["lots"] * bot.broker.marks[n] <= 0.12 * eq + 1e-6   # after each daily check: within cap + band
                assert abs(bot.state["positions"][n]["lots"] - p["lots"]) < 1e-6
    assert any(t.startswith("TRIM ") for t in trimmed)


def test_mt5_trims_part_of_a_position():
    fake = FakeMT5()
    mt5mod.use(fake)
    try:
        b = mt5mod.MT5Broker()
        b.open("XAUUSD", 1, 0.05, 1970.0)
        done, px = b.reduce("XAUUSD", 77, 0.027)
        req = fake.sent[-1]
        assert done == 0.02 and req["volume"] == 0.02 and req["position"] == 77 and req["type"] == fake.ORDER_TYPE_SELL
        assert b.reduce("XAUUSD", 77, 0.005) == (0.0, 0.0)               # below the broker minimum: nothing sent
        assert b.reduce("XAUUSD", 77, 0.05)[0] == 0.04                   # never closes the whole position
    finally:
        mt5mod.use(None)
