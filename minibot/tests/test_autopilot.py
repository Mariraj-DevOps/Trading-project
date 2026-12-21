import os

import pytest

from mini_bot.autopilot import AutoPilot
from mini_bot.brokers import AngelOne, Binance, Delta
from mini_bot.copilot_app import App

from test_copilot import DAY, make_desk

H = 3_600_000


def grant(d, names, setup="ride"):
    """Make the board say TRADE for these markets (the synthetic data rarely earns a real permission)."""
    real = d.board

    def board():
        b = real()
        for r in b["rows"]:
            if r["market"] in names:
                side = 1 if r["score"] >= 0 or not d.specs[r["market"]]["allow_short"] else -1
                r.update(permission="TRADE", plan=d.plan(r["market"], r["tf"], setup, side))
        return b
    d.board = board


def auto_app(tmp_path, cfg=None, live=False, names=("UPX",)):
    d = make_desk(tmp_path)
    d.cfg.auto = {"enabled": True, **(cfg or {})}
    sent = []
    app = App(d, auto_live=live)
    app.notify.send = sent.append
    grant(d, names)
    app.auto.entry_window = lambda r, now: True
    return d, app, sent


def test_entry_window_follows_the_backtest(tmp_path):
    ap = AutoPilot(App(make_desk(tmp_path)), {})
    bar = 1_766_102_400_000                       # 2025-12-19 00:00 UTC, a Friday
    crypto = {"group": "crypto", "tf": "4h", "bar_time": bar}
    assert ap.entry_window(crypto, bar + 4 * H + 60_000)                     # just after the candle closed
    assert not ap.entry_window(crypto, bar + 4 * H + 3 * H)                  # too late: the price has moved on
    assert not ap.entry_window(crypto, bar + 3 * H)                          # not finished yet
    india = {"group": "india_etf", "tf": "1d", "bar_time": bar}
    monday_morning = bar + 3 * DAY + 4 * H                                    # Mon 09:30 IST
    assert ap.entry_window(india, monday_morning)
    assert not ap.entry_window(india, bar + 2 * DAY + 4 * H)                 # Sunday
    assert not ap.entry_window(india, bar + 3 * DAY + 11 * H)                # Mon 16:30 IST: market closed


def test_off_unless_enabled(tmp_path):
    d = make_desk(tmp_path)
    grant(d, ["UPX"])
    app = App(d)
    app.auto.entry_window = lambda r, now: True
    app.auto.run()
    assert not d.journal() and app.state()["auto"]["enabled"] is False


def test_practice_enters_once_and_records_the_stop(tmp_path):
    d, app, sent = auto_app(tmp_path)
    app.auto.run()
    j = d.journal()
    assert len(j) == 1 and j[0]["auto"] == "practice" and j[0]["broker"] == "practice" and j[0]["market"] == "UPX"
    assert any("Practice:" in s for s in sent)
    t = d.journal()[0]
    x = d.feats[("UPX", "1d")]
    last = x.iloc[-1]
    stop = float(last["low"]) + 0.01 if t["side"] == 1 else float(last["high"]) - 0.01
    d.update_trade(t["id"], stop=stop, checked_ts=int(last["ts"]))         # pretend the last candle is new
    app.auto.run()
    c = d.journal()[0]
    assert c["status"] == "closed" and c["reason"] == "auto practice: stop"
    want = min(float(last["open"]), stop) if t["side"] == 1 else max(float(last["open"]), stop)
    assert c["exit"] == pytest.approx(want)
    app.auto.run()                                                         # same signal: never a second trade
    assert len(d.journal()) == 1


def test_practice_target(tmp_path):
    d, app, _ = auto_app(tmp_path)
    app.auto.run()
    t = d.journal()[0]
    last = d.feats[("UPX", "1d")].iloc[-1]
    tgt = float(last["high"]) - 0.01 if t["side"] == 1 else float(last["low"]) + 0.01
    far = t["entry"] - t["side"] * 1000
    d.update_trade(t["id"], target=tgt, stop=far, checked_ts=int(last["ts"]))
    app.auto.run()
    c = d.journal()[0]
    assert c["status"] == "closed" and c["reason"] == "auto practice: target"


def test_pause_stop_file_and_daily_cap(tmp_path):
    d, app, _ = auto_app(tmp_path, {"max_trades_day": 1}, names=("UPX", "QX"))
    open(os.path.join(d.folder, "STOP_AUTO"), "w").close()
    app.auto.run()
    assert not d.journal() and app.auto.summary()["paused"]
    os.remove(os.path.join(d.folder, "STOP_AUTO"))
    app.action("/api/auto", {"paused": True}, remote=True)                 # a phone may pause...
    app.auto.run()
    assert not d.journal()
    with pytest.raises(ValueError):
        app.action("/api/auto", {"paused": False}, remote=True)            # ...but not resume
    app.action("/api/auto", {"paused": False})
    app.auto.run()
    assert len(d.journal()) == 1                                           # two granted, own cap is one a day
    again = App(d)                                                         # remembered across restarts
    assert again.auto.state["acted"] and not again.auto.paused


def test_live_mode_needs_the_flag(tmp_path):
    d, app, _ = auto_app(tmp_path, {"mode": "live"}, live=False)
    s = app.auto.summary()
    assert s["mode"] == "practice" and "--auto-live" in s["note"]


class Angel:
    def __init__(self, status="ACTIVE"):
        self.status, self.calls = status, []
    def placeOrderFullResponse(self, o): self.calls.append(("order", o)); return {"status": True, "data": {"orderid": "X"}}
    def gttCreateRule(self, g): self.calls.append(("gtt", g)); return 5
    def gttDetails(self, gid): return {"data": {"status": self.status}}
    def gttCancelRule(self, g): self.calls.append(("cancel", g))
    def gttModifyRule(self, g): self.calls.append(("modify", g))


def live_app(tmp_path, client):
    d, app, sent = auto_app(tmp_path, {"mode": "live"}, live=True)
    d.specs["UPX"].update(broker="angel", broker_symbol="UPX-EQ", broker_token="1")
    d.brokers["angel"] = AngelOne({"live": True}, client=client)
    return d, app, sent


def test_live_entry_sends_entry_and_stop(tmp_path):
    c = Angel()
    d, app, sent = live_app(tmp_path, c)
    app.auto.run()
    t = d.journal()[0]
    assert t["auto"] == "live" and t["broker_ids"]["gtt_id"] == 5 and [k for k, _ in c.calls] == ["order", "gtt"]
    assert any(s.startswith("AUTO · LIVE Buy") for s in sent)


def test_live_stop_filled_at_broker_is_only_recorded(tmp_path):
    c = Angel()
    d, app, sent = live_app(tmp_path, c)
    app.auto.run()
    c.status, n = "TRIGGERED", len(c.calls)
    app.auto.run()
    t = d.journal()[0]
    assert t["status"] == "closed" and t["exit"] == t["stop"] and len(c.calls) == n      # nothing sold twice


def test_live_exit_only_when_broker_confirms(tmp_path):
    c = Angel()
    d, app, sent = live_app(tmp_path, c)
    app.auto.run()
    t = d.journal()[0]
    real = d.manage
    d.manage = lambda tr: {**real(tr), "action": "EXIT", "advice": ["time is up"], "price": tr["entry"]}
    c.status = "CANCELLED"                                                 # unclear: never sell blind
    app.auto.run()
    app.auto.run()
    assert d.journal()[0]["status"] == "open" and sum("couldn't confirm" in s for s in sent) == 1
    c.status = "ACTIVE"
    app.auto.run()
    assert d.journal()[0]["status"] == "closed" and [k for k, _ in c.calls][-2:] == ["order", "cancel"]
    assert c.calls[-2][1]["transactiontype"] == "SELL"


def test_live_failure_pauses(tmp_path):
    class Broken(Angel):
        def gttCreateRule(self, g): raise RuntimeError("GTT refused")
    d, app, sent = live_app(tmp_path, Broken())
    app.auto.run()
    assert not d.journal() and app.auto.paused and any("paused" in s for s in sent)


def test_still_open_for_each_broker():
    t = {"market": "BTCUSDT", "side": 1, "qty": 0.015, "broker_ids": {"product_id": 27, "size": 15, "stop_id": "9"}}
    size = {"v": 15}
    d = Delta({"live": True}, http=lambda m, p, b, q, a: {"size": size["v"]})
    assert d.still_open(t) is True
    size["v"] = 0
    assert d.still_open(t) is False

    class Ex:
        status = "open"
        def fetch_order(self, i, s): return {"status": self.status}
    ex = Ex()
    b = Binance({"live": True}, exchange=ex)
    assert b.still_open(t) is True
    ex.status = "closed"
    assert b.still_open(t) is False
    ex.status = "canceled"
    assert b.still_open(t) is None
    assert AngelOne({"live": True}, client=Angel("EXECUTED")).still_open({**t, "broker_ids": {"gtt_id": 1}}) is False
    assert AngelOne({"live": False}).still_open(t) is None


def test_live_tighten_moves_the_broker_stop(tmp_path):
    c = Angel()
    d, app, sent = live_app(tmp_path, c)
    app.auto.run()
    t = d.journal()[0]
    new = t["stop"] + 0.5 * (t["entry"] - t["stop"])
    real = d.manage
    d.manage = lambda tr: {**real(tr), "action": "TIGHTEN", "new_stop": new, "advice": ["lock it in"]}
    app.auto.run()
    assert d.journal()[0]["stop"] == pytest.approx(new) and c.calls[-1][0] == "modify"
    assert c.calls[-1][1]["triggerprice"] == round(new, 2)


def test_refused_sell_keeps_the_trade_open_and_pauses(tmp_path):
    class Refuses(Angel):
        def placeOrderFullResponse(self, o):
            if o["transactiontype"] == "SELL":
                return {"status": False, "message": "RMS rejected"}
            return super().placeOrderFullResponse(o)
    d, app, sent = live_app(tmp_path, Refuses())
    app.auto.run()
    real = d.manage
    d.manage = lambda tr: {**real(tr), "action": "EXIT", "advice": ["time is up"], "price": tr["entry"]}
    app.auto.run()
    assert d.journal()[0]["status"] == "open" and app.auto.paused and any("RMS rejected" in s for s in sent)
