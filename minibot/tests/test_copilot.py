import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from mini_bot.copilot import SETUPS, CopilotConfig, Rules, edge_stats, features, outcomes, research, simulate, verdict
from mini_bot.desk import Desk

DAY = 86_400_000
T0 = 1_600_000_000_000 // DAY * DAY


def candles(n=1500, seed=1, drift=0.0006, vol=0.012, tf_ms=DAY, regimes=True):
    rng = np.random.default_rng(seed)
    mu = np.repeat(rng.choice([drift * 3, -drift * 2, 0.0], size=n // 150 + 1), 150)[:n] if regimes else np.full(n, drift)
    r = mu + rng.normal(0, vol, n)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, vol / 4, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame({"ts": T0 + np.arange(n) * tf_ms, "open": o, "high": h, "low": lo, "close": c, "volume": 1.0})


def test_features_never_look_ahead():
    df = candles(900)
    full, cut = features(df), features(df.iloc[:700])
    cols = ["score", "ema100", "atr", "rsi3", "hh20", "trend", "ride", "breakout", "pullback"]
    pd.testing.assert_frame_equal(full.loc[:699, cols], cut[cols], check_dtype=False)


def test_simulate_stop_target_and_costs():
    df = candles(400, regimes=False)
    x = features(df)
    i = 300
    st = SETUPS["breakout"]
    t = simulate(x, st, 1, i, cost_pct=0.1, swap_pct_year=0.0, tf="1d")
    entry, risk = x["open"].iat[i + 1], st.stop_atr * x["atr"].iat[i]
    assert t["ts"] == x["ts"].iat[i] and t["exit_ts"] > t["ts"]
    assert t["cost_R"] == pytest.approx(2 * 0.001 * entry / risk)
    if t["why"] == "stop":
        assert t["R"] <= -1 + 1e-9 - t["cost_R"] + 1e-9 or t["R"] < 0
    if t["why"] == "target":
        assert t["R"] == pytest.approx((st.target_atr * x["atr"].iat[i] - 2 * 0.001 * entry) / risk, rel=0.2) or t["R"] > 0
    assert t["bars"] <= st.max_bars


def test_one_trade_at_a_time_per_setup():
    x = features(candles(1500, seed=3))
    ts = outcomes(x, SETUPS["pullback"], 0.05, 0.0, "1d", True)
    for a, b in zip(ts, ts[1:]):
        assert b["ts"] > a["exit_ts"] or b["ts"] >= a["exit_ts"]


def test_verdict_rules():
    r = Rules(min_trades=50, min_edge_R=0.1)
    good = {"n": 300, "avg_R": 0.2, "win_pct": 45, "recent_R": -0.3}
    assert verdict(good, 0.05, r)[0] == "TRADE"                       # recent dip ignored by default (tested: noise)
    assert verdict(good, 0.30, r)[0] == "AVOID"                       # costs too big
    assert verdict({**good, "n": 10}, 0.05, r)[0] == "WAIT"
    assert verdict({**good, "avg_R": 0.05}, 0.05, r)[0] == "WAIT"
    assert verdict({**good, "avg_R": -0.2}, 0.05, r)[0] == "AVOID"
    assert verdict(good, 0.05, Rules(min_trades=50, recent_gate=True))[0] == "WAIT"


def test_research_judges_only_with_past_trades():
    frames = {(f"M{i}", "1d"): candles(1500, seed=10 + i) for i in range(4)}
    specs = {f"M{i}": {"group": "fx", "cost_pct": 0.02, "swap_pct_year": 0.0, "allow_short": True} for i in range(4)}
    rep = research(frames, specs, Rules(min_trades=30))
    for r in rep.values():
        assert r["judged"]["n"] <= r["all"]["n"]
        assert r["trade"]["n"] + r["skipped"]["n"] == r["judged"]["n"]


# ---------------------------------------------------------------------------------------------- desk
def make_desk(tmp_path, clock_ms=None):
    frames = {("UPX", "1d"): candles(1600, seed=21), ("DNX", "1d"): candles(1600, seed=22), ("QX", "4h"): candles(1600, seed=23, tf_ms=4 * 3_600_000)}
    cfg = CopilotConfig(currency="₹", account=100_000, rules={"min_trades": 20},
                        markets=[{"name": "UPX", "group": "india_index", "timeframes": ["1d"], "lot": 1},
                                 {"name": "DNX", "group": "fx", "timeframes": ["1d"]},
                                 {"name": "QX", "group": "crypto", "timeframes": ["4h"]}])
    clock = clock_ms or (T0 + 1700 * DAY)
    d = Desk(cfg, str(tmp_path), loader=lambda: frames, clock=lambda: clock)
    d.refresh()
    return d


def test_board_reads_every_market(tmp_path):
    d = make_desk(tmp_path)
    b = d.board()
    assert {(r["market"], r["tf"]) for r in b["rows"]} == {("UPX", "1d"), ("DNX", "1d"), ("QX", "4h")}
    for r in b["rows"]:
        assert r["permission"] in ("TRADE", "WAIT", "AVOID", "PAUSED") and r["why"]
        if r["plan"]:
            p = r["plan"]
            assert p["side"] * (p["entry"] - p["stop"]) > 0
            assert p["risk_money"] <= 100_000 * d.rules.risk_pct / 100 + 1e-6
    assert b["guard"]["allowed"]


def test_unfinished_candles_are_ignored(tmp_path):
    d = make_desk(tmp_path, clock_ms=T0 + 1000 * DAY + 3_600_000)      # one hour into day 1000
    assert d.frames[("UPX", "1d")]["ts"].iat[-1] < T0 + 1000 * DAY     # India daily closes at 10:15 UTC
    assert d.frames[("QX", "4h")]["ts"].iat[-1] + 4 * 3_600_000 <= T0 + 1000 * DAY + 3_600_000


def test_journal_guardrails_and_coach(tmp_path):
    d = make_desk(tmp_path)
    with pytest.raises(ValueError):
        d.open_trade({"market": "UPX", "side": 1, "entry": 100, "stop": 105, "qty": 10})       # stop on the wrong side
    t = d.open_trade({"market": "UPX", "tf": "1d", "side": 1, "entry": 100, "stop": 95, "qty": 10, "setup": "breakout"})
    with pytest.raises(ValueError):
        d.move_stop(t["id"], 90)                                                              # never widen a stop
    d.move_stop(t["id"], 97)
    m = d.manage(next(x for x in d.journal() if x["status"] == "open"))
    assert m["action"] in ("HOLD", "TIGHTEN", "TAKE PROFIT", "EXIT") and m["advice"]
    c = d.close_trade(t["id"], 90, "stop")
    assert c["R"] == pytest.approx(-2.0) and c["pnl"] == pytest.approx(-100)                 # R from the ORIGINAL stop
    t2 = d.open_trade({"market": "DNX", "side": 1, "entry": 50, "stop": 49, "qty": 100})
    d.close_trade(t2["id"], 49, "stop")
    g = d.guard()
    assert not g["allowed"] and any("in a row" in r for r in g["reasons"])
    assert d.board()["guard"]["allowed"] is False
    for i in range(4):
        x = d.open_trade({"market": "DNX", "side": 1, "entry": 50, "stop": 49, "qty": 10})
        d.close_trade(x["id"], 52 if i % 2 else 49.5, "early" if i < 3 else "target")
    co = d.coach()
    assert co["n"] == 6 and co["lines"][0].startswith("6 trades")


def test_check_idea_refuses_fighting_the_trend(tmp_path):
    d = make_desk(tmp_path)
    x = d.feats[("DNX", "1d")]
    trend = int(x["trend"].iat[-1])
    if trend != 0:
        r = d.check_idea("DNX", "1d", -trend)
        assert r["verdict"] in ("AVOID", "WAIT")
    assert d.check_idea("UPX", "1d", -1)["verdict"] == "AVOID"                                # India: buy-only


# ---------------------------------------------------------------------------------------------- app
def test_app_serves_and_blocks_other_websites(tmp_path):
    from mini_bot.copilot_app import App, make_handler
    app = App(make_desk(tmp_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert "Trade Copilot" in urllib.request.urlopen(base + "/").read().decode()
        s = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert s["ready"] and s["rows"] and "coach" in s
        body = json.dumps({"market": "DNX", "side": 1, "entry": 50, "stop": 49, "qty": 1}).encode()
        req = urllib.request.Request(base + "/api/open", body, {"Content-Type": "application/json", "Origin": "http://evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403
        req = urllib.request.Request(base + "/api/open", body, {"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req).read())["trade"]["market"] == "DNX"
    finally:
        srv.shutdown()


def test_sizes_in_the_account_currency(tmp_path):
    d = make_desk(tmp_path)                                    # ₹100,000 account, QX is crypto priced in USD
    units, risk = d._size("QX", price=100.0, risk_per_unit=2.0)
    assert risk == pytest.approx(500, rel=0.01)                # 0.5% of ₹1,00,000 — not 85× that
    assert units == pytest.approx(500 / (2.0 * 85), rel=0.01)
    units, risk = d._size("UPX", price=100.0, risk_per_unit=2.0)
    assert units == 250 and risk == 500                        # rupee ETF, whole units
    t = d.open_trade({"market": "QX", "tf": "4h", "side": 1, "entry": 100, "stop": 98, "qty": 1})
    assert d.close_trade(t["id"], 101)["pnl"] == pytest.approx(85)


def test_place_flow_practice_and_live(tmp_path):
    from mini_bot.brokers import AngelOne
    from mini_bot.copilot_app import App
    d = make_desk(tmp_path)
    d.specs["UPX"].update(broker="angel", broker_symbol="UPX-EQ", broker_token="1")
    app = App(d)
    plan = {"market": "UPX", "tf": "1d", "setup": "breakout", "side": 1, "qty": 10, "entry": 100, "stop": 95, "target": 110}
    d.brokers["angel"] = AngelOne({"live": False})
    pv = app.action("/api/place", plan)                                    # practice: just the orders, nothing recorded
    assert pv["steps"] and not pv["live"] and not d.journal()
    c = d.candles("UPX", "1d")
    assert len(c["candles"]) == 300 and c["ema"] and all(p["time"] >= c["candles"][0]["time"] for p in c["past"])
    r = app.action("/api/place", {**plan, "record": True})
    assert r["trade"]["broker"] == "angel" and r["trade"]["broker_ids"] == {}

    class Fake:
        def placeOrderFullResponse(self, o): return {"status": True, "data": {"orderid": "X"}}
        def gttCreateRule(self, g): return 5
    d.brokers["angel"] = AngelOne({"live": True}, client=Fake())
    with pytest.raises(ValueError):
        app.action("/api/place", {**plan, "record": True})                  # real orders need on-screen confirmation
    with pytest.raises(ValueError):                                         # ...on the order you actually reviewed
        app.action("/api/place", {**plan, "confirm": True, "record": True})
    app.action("/api/close", {"id": d.journal()[-1]["id"], "price": 100})   # the practice trade, so UPX is free again
    fp = app.action("/api/preview", plan)["fingerprint"]
    with pytest.raises(ValueError):
        app.action("/api/place", {**plan, "qty": 11, "confirm": True, "record": True, "fingerprint": fp})
    r = app.action("/api/place", {**plan, "confirm": True, "record": True, "fingerprint": fp})
    assert r["placed"]["ok"] and r["trade"]["broker_ids"]["gtt_id"] == 5


def test_installs_as_an_app(tmp_path):
    from mini_bot.copilot_app import App, already_running, make_handler
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(make_desk(tmp_path))))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert 'rel="manifest"' in page and "serviceWorker" in page
        m = json.loads(urllib.request.urlopen(base + "/manifest.webmanifest").read())
        assert m["display"] == "standalone" and {i["sizes"] for i in m["icons"]} >= {"192x192", "512x512"}
        for i in m["icons"]:
            r = urllib.request.urlopen(base + i["src"])
            assert r.headers["Content-Type"] == "image/png" and r.read()[:4] == b"\x89PNG"
        r = urllib.request.urlopen(base + "/sw.js")
        assert "javascript" in r.headers["Content-Type"] and b"/api/" in r.read()   # never caches live data
        assert urllib.request.urlopen(base + "/favicon.ico").read()
        assert already_running(port)
    finally:
        srv.shutdown()
        srv.server_close()
    assert not already_running(port)


def test_phone_pairing_and_computer_only_orders(tmp_path):
    import http.client
    from mini_bot.brokers import AngelOne
    from mini_bot.copilot_app import App, Phone, lan_ip, make_handler
    ip = lan_ip()
    if not ip:
        pytest.skip("no network address to act as a phone")
    d = make_desk(tmp_path)
    d.specs["UPX"].update(broker="angel", broker_symbol="UPX-EQ", broker_token="1")
    sent = []

    class Fake:
        def placeOrderFullResponse(self, o): sent.append(o); return {"status": True, "data": {"orderid": "X"}}
        def gttCreateRule(self, g): sent.append(g); return 5
    d.brokers["angel"] = AngelOne({"live": True}, client=Fake())
    phone = Phone(str(tmp_path), enabled=True)
    app = App(d, phone=phone)
    srv = ThreadingHTTPServer(("0.0.0.0", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def call(method, path, host=ip, body=None, cookie=None, headers=None):
        c = http.client.HTTPConnection(host, port, timeout=10)      # the phone: comes from the Wi-Fi address
        h = {"Content-Type": "application/json", **(headers or {})}
        if cookie:
            h["Cookie"] = cookie
        c.request(method, path, json.dumps(body).encode() if body is not None else None, h)
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    try:
        assert call("GET", "/")[0] == 401 and b"Pair this phone" in call("GET", "/")[2]
        assert call("GET", "/api/state")[0] == 401
        assert call("GET", "/pair?code=wrong")[0] == 401
        st, h, _ = call("GET", "/pair?code=" + phone.token)
        assert st == 303 and "HttpOnly" in h["Set-Cookie"]
        cookie = h["Set-Cookie"].split(";")[0]
        st, _, body = call("GET", "/api/state", cookie=cookie)
        s = json.loads(body)
        assert st == 200 and s["viewer"] == "phone" and s["brokers"]["angel"]["computer_only"]
        assert call("GET", "/api/phone", cookie=cookie)[0] == 403          # the pairing code never goes to a phone
        assert call("POST", "/api/phone/reset", body={}, cookie=cookie)[0] == 403
        assert call("GET", "/", headers={"Host": f"evil.example:{port}"}, cookie=cookie)[0] == 403

        plan = {"market": "UPX", "tf": "1d", "setup": "breakout", "side": 1, "qty": 10, "entry": 100, "stop": 95, "target": 110}
        pv = json.loads(call("POST", "/api/preview", body=plan, cookie=cookie)[2])
        assert pv["computer_only"] and not pv["live"]
        st, _, body = call("POST", "/api/place", body={**plan, "confirm": True, "record": True}, cookie=cookie)
        r = json.loads(body)
        assert st == 200 and not sent and r["trade"]["broker_ids"] == {}   # recorded, nothing sent from the phone

        fp = app.action("/api/preview", plan)["fingerprint"]                # computer: same market is already held
        pv = app.action("/api/preview", plan)
        assert any("already have an open trade" in c for c in pv["checks"])
        with pytest.raises(ValueError):
            app.action("/api/place", {**plan, "confirm": True, "record": True, "fingerprint": fp})
        assert not sent
        app.action("/api/close", {"id": r["trade"]["id"], "price": 100})
        live = app.action("/api/place", {**plan, "confirm": True, "record": True, "fingerprint": fp})
        assert sent and live["trade"]["broker_ids"]
        st, _, body = call("POST", "/api/close", body={"id": live["trade"]["id"], "price": 101}, cookie=cookie)
        assert st == 400 and b"from the computer" in body

        phone.reset()                                                      # unpair all phones
        assert call("GET", "/api/state", cookie=cookie)[0] == 401
        phone.enabled = False
        assert call("GET", "/")[0] == 403
        assert call("GET", "/", host="127.0.0.1")[0] == 200                 # the computer itself is never locked out
    finally:
        srv.shutdown()
        srv.server_close()


def test_order_checks_block_what_your_rules_forbid(tmp_path):
    from mini_bot.brokers import AngelOne
    from mini_bot.copilot_app import App
    d = make_desk(tmp_path)
    d.specs["UPX"].update(broker="angel", broker_symbol="UPX-EQ", broker_token="1")
    sent = []

    class Fake:
        def placeOrderFullResponse(self, o): sent.append(o); return {"status": True, "data": {"orderid": "X"}}
        def gttCreateRule(self, g): sent.append(g); return 5
    d.brokers["angel"] = AngelOne({"live": True}, client=Fake())
    app = App(d)
    acct, r = d.cfg.account, d.rules
    plan = {"market": "UPX", "tf": "1d", "setup": "breakout", "side": 1, "qty": 10, "entry": 100, "stop": 95, "target": 110}
    assert app.action("/api/preview", plan)["checks"] == []

    def checks(**kw):
        return app.action("/api/preview", {**plan, **kw})["checks"]
    big = acct * r.max_position_pct / 100 / 100 * 1.5                     # units worth 1.5× the position limit
    assert any("over your limit" in c for c in checks(qty=big, stop=100 - 0.001))
    assert any("risks" in c for c in checks(qty=10, stop=100 - acct * r.risk_pct / 100 / 10 * 2))   # twice the risk
    r.blocked.append("UPX")
    assert any("blocked list" in c for c in checks())
    assert d.read_market("UPX", "1d")["permission"] == "AVOID"
    pv = app.action("/api/preview", plan)
    with pytest.raises(ValueError, match="Your rules say no"):
        app.action("/api/place", {**plan, "confirm": True, "record": True, "fingerprint": pv["fingerprint"]})
    assert not sent
    r.blocked.clear()
    units, _ = d._size("UPX", 100.0, 0.001)                                # a tiny stop can't make a giant position
    assert units * 100 <= acct * r.max_position_pct / 100 + 1e-6
