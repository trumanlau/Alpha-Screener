#!/usr/bin/env python3
"""Unit tests for news_fetch.py — parsing, matching, tiering, EDGAR."""

from datetime import datetime, timezone

import news_fetch as nf

RSS_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
<title>CNBC Top News</title>
<item><title>Broadcom stock jumps after earnings</title>
<link>https://www.cnbc.com/2026/12/29/broadcom.html</link>
<pubDate>Mon, 29 Dec 2026 05:00:00 GMT</pubDate></item>
<item><title>Stocks little changed on Monday</title>
<link>https://www.cnbc.com/2026/12/29/markets.html</link>
<pubDate>Mon, 29 Dec 2026 04:00:00 GMT</pubDate></item>
</channel></rss>"""

WATCHED = [
    {"ticker": "AVGO", "name": "Broadcom Inc"},
    {"ticker": "APP", "name": "AppLovin Corp"},
    {"ticker": "META", "name": "Meta Platforms Inc"},
]


def test_parse_rss_basic():
    items = nf.parse_rss(RSS_SAMPLE, "CNBC")
    assert len(items) == 2
    assert items[0]["title"].startswith("Broadcom")
    assert items[0]["source"] == "CNBC"
    assert items[0]["time"].startswith("2026-12-29T05:00")


def test_parse_rss_garbage_is_empty():
    assert nf.parse_rss("not xml at all", "CNBC") == []


def test_title_matches_company_name():
    assert nf.title_matches("Broadcom stock jumps after earnings",
                             WATCHED) == "AVGO"
    assert nf.title_matches("Meta Platforms unveils new AI model",
                             WATCHED) == "META"


def test_title_matches_ticker_token():
    assert nf.title_matches("AVGO rallies into the close", WATCHED) == "AVGO"


def test_title_no_false_positive_on_common_words():
    # "App" (mixed case, a common word) must not match ticker APP, and
    # AppLovin's name must not leak into generic app headlines.
    assert nf.title_matches("App developers cheer new store rules",
                            WATCHED) is None
    assert nf.title_matches("Weather improves for the weekend",
                            WATCHED) is None


def _fake_submissions():
    return {
        "name": "Broadcom Inc.",
        "filings": {"recent": {
            "form": ["4", "8-K", "10-Q"],
            "filingDate": ["2026-12-28", "2026-12-20", "2026-11-02"],
            "accessionNumber": ["0001-26-1", "0001-26-2", "0001-26-3"],
            "primaryDocument": ["f4.htm", "f8k.htm", "f10q.htm"],
        }},
    }


def test_edgar_latest_material_filing():
    table = {"0": {"ticker": "AVGO", "cik_str": 1730168, "title": "Broadcom"}}

    def fake_get_json(url, ua):
        if "company_tickers" in url:
            return table
        return _fake_submissions()

    now = datetime(2026, 12, 29, tzinfo=timezone.utc)
    items = nf.fetch_edgar_items(WATCHED[:1], get_json=fake_get_json,
                                 sleep=lambda s: None, now=now)
    assert len(items) == 1
    it = items[0]
    assert it["tag"] == "公告" and it["source"] == "SEC EDGAR"
    assert it["ticker"] == "AVGO"
    assert "8-K" in it["title"]  # the Form 4 ahead of it is skipped
    assert it["time"] == "2026-12-20"
    assert "/Archives/edgar/data/1730168/" in it["url"]


def test_edgar_stale_filing_excluded():
    table = {"0": {"ticker": "AVGO", "cik_str": 1730168, "title": "Broadcom"}}

    def fake_get_json(url, ua):
        if "company_tickers" in url:
            return table
        data = _fake_submissions()
        data["filings"]["recent"]["filingDate"] = ["2026-10-01"] * 3
        return data

    now = datetime(2026, 12, 29, tzinfo=timezone.utc)
    items = nf.fetch_edgar_items(WATCHED[:1], get_json=fake_get_json,
                                 sleep=lambda s: None, now=now)
    assert items == []


def test_edgar_skips_hk_tickers():
    watched = [{"ticker": "0700.HK", "name": "Tencent"}]
    items = nf.fetch_edgar_items(watched, get_json=lambda u, a: {},
                                 sleep=lambda s: None)
    assert items == []


def test_compose_tiers_dedupe_and_cap():
    edgar = [{"title": "AVGO filing", "url": "u1", "time": "2026-12-28"}]
    matched = [
        {"title": "Broadcom jumps", "url": "u2", "time": "2026-12-29T01:00:00+00:00"},
        {"title": "broadcom   jumps", "url": "u3", "time": "2026-12-29T02:00:00+00:00"},
    ]
    general = [{"title": "Markets flat", "url": "u4",
                "time": "2026-12-29T03:00:00+00:00"}]
    out = nf.compose(edgar, matched, general)
    # tier order wins over recency; of the whitespace/case duplicate
    # pair the newer one (u3, 02:00) is kept and u2 drops
    assert [it["url"] for it in out] == ["u1", "u3", "u4"]


def test_compose_cap_is_ten():
    general = [{"title": "H%d" % i, "url": "u%d" % i,
                "time": "2026-12-29T00:00:00+00:00"} for i in range(15)]
    assert len(nf.compose([], [], general)) == 10
