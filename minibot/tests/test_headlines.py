import json
from email.utils import format_datetime
from datetime import datetime, timezone

from mini_bot import headlines as H

NOW = 1_797_700_000_000          # ms


def rss(items):
    body = "".join(f"<item><title>{t} - {s}</title><link>https://news.example/{i}</link>"
                   f"<pubDate>{format_datetime(datetime.fromtimestamp(ms / 1000, timezone.utc))}</pubDate>"
                   f"<source url='https://src.example'>{s}</source></item>" for i, (t, s, ms) in enumerate(items))
    return f"<?xml version='1.0'?><rss version='2.0'><channel><title>x</title>{body}</channel></rss>".encode()


def test_reads_google_news_and_yahoo():
    got = H.google("Bank Nifty", get=lambda url: rss([("Bank Nifty ends higher", "Economic Times", NOW - 3_600_000)]))
    assert got[0]["title"] == "Bank Nifty ends higher" and got[0]["source"] == "Economic Times"
    assert got[0]["link"].startswith("https://") and abs(got[0]["time"] - (NOW - 3_600_000)) < 1000
    seen = []
    y = H.yahoo("Bitcoin", get=lambda url: seen.append(url) or json.dumps({"news": [
        {"title": "Bitcoin slips", "publisher": "Reuters", "link": "javascript:alert(1)", "providerPublishTime": NOW // 1000}]}).encode())
    assert "q=Bitcoin" in seen[0] and y[0]["title"] == "Bitcoin slips" and y[0]["link"] == ""   # only web links


def test_search_words_per_market():
    assert H.query_for("BTCUSDT", {"group": "crypto"}) == "Bitcoin"
    assert H.query_for("BANKBEES", {"group": "india_sector", "news": "Bank Nifty"}) == "Bank Nifty"
    assert H.query_for("XAUUSD", {"group": "metals"}) == "XAUUSD"


def test_each_headline_once_and_one_source_down_is_fine(tmp_path):
    calls = {"n": 0}

    def src_a(q):
        calls["n"] += 1
        return [H._item("Gold hits record", "Mint", "https://a/1", NOW - 60_000),
                H._item("Old story", "Mint", "https://a/2", NOW - 5 * 86_400_000)]     # older than 3 days: dropped

    def src_b(q):
        raise OSError("down")

    w = H.NewsWatch(str(tmp_path), sources=(src_a, src_b), every_minutes=20)
    first = w.update({"XAUUSD": "gold price"}, NOW)
    assert [i["title"] for i in first["XAUUSD"]] == ["Gold hits record"]
    assert w.update({"XAUUSD": "gold price"}, NOW + 60_000) == {} and calls["n"] == 1     # not due yet
    again = w.update({"XAUUSD": "gold price"}, NOW + 21 * 60_000)
    assert again["XAUUSD"] == []                                                          # already told you
    w2 = H.NewsWatch(str(tmp_path), sources=(src_a,))                                     # remembered after a restart
    assert w2.latest("XAUUSD")[0]["title"] == "Gold hits record" and not w2.update({"XAUUSD": "g"}, NOW + 42 * 60_000)["XAUUSD"]


def test_app_shows_news_and_alerts_only_for_open_trades(tmp_path):
    from test_copilot import make_desk
    from mini_bot.copilot_app import App, _ms
    d = make_desk(tmp_path)
    now = d.clock()
    stories = {"DNX": [H._item("DNX central bank surprise", "Reuters", "https://r/1", now - 60_000)],
               "UPX": [H._item("UPX sector rally", "Mint", "https://m/1", now - 120_000)]}

    def src(q):
        return stories.get(q, [])
    sent = []
    app = App(d, news=H.NewsWatch(str(tmp_path), sources=(src,)))
    app.notify.send = sent.append
    t = d.open_trade({"market": "DNX", "side": 1, "entry": 50, "stop": 49, "qty": 1})
    assert _ms(t["opened"]) <= now
    j = d.journal()
    j[-1]["opened"] = datetime.fromtimestamp((now - 3_600_000) / 1000, timezone.utc).isoformat()   # opened an hour ago
    d._save_journal(j)
    app.update_news()
    assert len(sent) == 1 and "DNX central bank surprise" in sent[0] and "open trade" in sent[0]
    s = app.state()
    o = next(x for x in s["open"] if x["market"] == "DNX")
    assert o["news"][0]["title"] == "DNX central bank surprise" and o["news"][0]["new"]
    app.update_news()
    assert len(sent) == 1                                                                 # once only
