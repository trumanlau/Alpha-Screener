#!/usr/bin/env python3
"""Headlines builder — market news box for the dashboard mascot band.

Display-only layer: builds data/headlines.json for the news box in
index.html's brand band. It NEVER feeds the ML score, signal selection,
the composite Correction Risk score, or emails.

Relevance order (highest first):
  1. SEC EDGAR latest filings (8-K / 10-Q / 10-K and amendments) for the
     US tickers the screener is currently signalling or tracking —
     labelled tag "公告".
  2. CNBC / RTHK finance RSS headlines whose title matches a signal or
     ledger ticker / company name.
  3. General CNBC market headlines as filler.

Only title + source + time + original link are stored — never full
text, images, or summaries. At most 14 items are stored (the page shows
10). Sources are deduped and each tier is time-descending.

Failure behaviour mirrors risk_panels.py: every source is fetched
inside its own try/except, and if a run produces no items at all, the
previous file's items are carried over (flagged "carried_over") so a
transient outage never blanks the box. EDGAR is queried with a declared
User-Agent at well under its 10 req/s fair-access limit.
"""

import argparse
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pytz

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "data" / "headlines.json"
SIGNALS_PATH = ROOT / "data" / "signals.json"
LEDGER_PATH = ROOT / "data" / "signal_lifecycle.json"

RSS_UA = "Mozilla/5.0 (compatible; AlphaScreener/1.0; dashboard headlines)"
EDGAR_UA = "alpha-screener/1.0 (dashboard research; contact: noreply@example.com)"
EDGAR_FORMS = {"8-K", "10-Q", "10-K", "8-K/A", "10-Q/A", "10-K/A"}
EDGAR_MAX_TICKERS = 15
EDGAR_LOOKBACK_DAYS = 14
EDGAR_PAUSE_S = 0.12  # ~8 req/s worst case, under EDGAR's 10 req/s cap
MAX_ITEMS = 14

CNBC_FEEDS = [
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("CNBC", "https://www.cnbc.com/id/10000739/device/rss/rss.html"),
    ("CNBC", "https://www.cnbc.com/id/20910258/device/rss/rss.html"),
]
RTHK_FEEDS = [
    ("RTHK 財經", "https://rthk.hk/rthk/news/rss/c_expressnews_cfinance.xml"),
]

_NAME_SUFFIXES = {
    "inc", "corp", "corporation", "ltd", "limited", "plc", "holdings",
    "holding", "group", "co", "company", "sa", "nv", "ag", "the",
}
_GENERIC_FIRST_WORDS = {"global", "united", "american", "national", "first"}


# ---------------------------------------------------------------- fetchers

def http_get(url, ua, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_get_json(url, ua, timeout=20):
    return json.loads(http_get(url, ua, timeout=timeout))


# ---------------------------------------------------------------- RSS

def parse_rss(text, source):
    """Parse an RSS 2.0 body into [{title, url, time}] (time = UTC ISO)."""
    items = []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return items
    for node in root.iter("item"):
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        raw_date = (node.findtext("pubDate") or "").strip()
        if not title or not link:
            continue
        items.append({
            "source": source,
            "title": title,
            "url": link,
            "time": _rss_time_iso(raw_date),
        })
    return items


def _rss_time_iso(raw):
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


# ---------------------------------------------------------------- watched

def load_watched():
    """Watched names from the latest scan + lifecycle ledger.

    Returns [{ticker, name}] with live signals first (they outrank
    tracked-only names for the EDGAR budget), deduped by ticker.
    """
    watched = []
    seen = set()

    def add(ticker, name):
        t = (ticker or "").strip().upper()
        if not t or t in seen:
            return
        seen.add(t)
        watched.append({"ticker": t, "name": (name or "").strip()})

    try:
        signals = json.loads(SIGNALS_PATH.read_text(encoding="utf-8"))
        for s in signals.get("signals") or []:
            add(s.get("ticker") or s.get("id"), s.get("name"))
    except Exception as exc:
        print("[news_fetch] signals.json unreadable: " + repr(exc),
              file=sys.stderr)
    try:
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        for rec in ledger.get("open") or []:
            add(rec.get("ticker"), rec.get("name"))
    except Exception as exc:
        print("[news_fetch] signal_lifecycle.json unreadable: " + repr(exc),
              file=sys.stderr)
    return watched


def is_us_ticker(ticker):
    return not ticker.upper().endswith((".HK", ".SS", ".SZ", ".L", ".T"))


def _name_terms(name):
    """Company-name match terms: the cleaned full name plus its first
    word when that word is distinctive enough to match on its own."""
    words = re.findall(r"[A-Za-z][A-Za-z&.'-]*", name or "")
    core = [w for w in words if w.lower().strip(".'") not in _NAME_SUFFIXES]
    terms = []
    if core:
        terms.append(" ".join(core))
        first = core[0].strip(".'")
        if len(first) >= 4 and first.lower() not in _GENERIC_FIRST_WORDS:
            terms.append(first)
    return terms


def title_matches(title, watched):
    """Return the watched ticker a headline is about, or None.

    Ticker match is a case-sensitive standalone-token match (so "App"
    never matches APP); company-name match is a case-insensitive
    substring match on the cleaned name or its distinctive first word.
    """
    if not title:
        return None
    lower = title.lower()
    for w in watched:
        t = w["ticker"]
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])",
                     title):
            return t
        for term in _name_terms(w["name"]):
            if term and term.lower() in lower:
                return t
    return None


# ---------------------------------------------------------------- EDGAR

def fetch_edgar_items(watched, get_json=None, sleep=time.sleep,
                      now=None):
    """Latest material filing per watched US ticker, newest first."""
    get_json = get_json or http_get_json
    now = now or datetime.now(timezone.utc)
    us = [w for w in watched if is_us_ticker(w["ticker"])]
    if not us:
        return []
    try:
        table = get_json("https://www.sec.gov/files/company_tickers.json",
                         EDGAR_UA)
    except Exception as exc:
        print("[news_fetch] EDGAR ticker table failed: " + repr(exc),
              file=sys.stderr)
        return []
    cik_by_ticker = {}
    for row in (table or {}).values():
        t = (row.get("ticker") or "").upper()
        if t:
            cik_by_ticker[t] = row.get("cik_str")
    cutoff = (now - timedelta(days=EDGAR_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    items = []
    checked = 0
    for w in us:
        if checked >= EDGAR_MAX_TICKERS:
            break
        cik = cik_by_ticker.get(w["ticker"])
        if cik is None:
            continue
        checked += 1
        if checked > 1:
            sleep(EDGAR_PAUSE_S)
        url = "https://data.sec.gov/submissions/CIK%010d.json" % int(cik)
        try:
            data = get_json(url, EDGAR_UA)
        except Exception as exc:
            print("[news_fetch] EDGAR " + w["ticker"] + " failed: "
                  + repr(exc), file=sys.stderr)
            continue
        item = _latest_filing_item(w, int(cik), data, cutoff)
        if item:
            items.append(item)
    items.sort(key=lambda it: it["time"], reverse=True)
    return items


def _latest_filing_item(w, cik, data, cutoff):
    recent = ((data or {}).get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    accs = recent.get("accessionNumber") or []
    docs = recent.get("primaryDocument") or []
    for i, form in enumerate(forms):
        if form not in EDGAR_FORMS:
            continue
        filed = dates[i] if i < len(dates) else ""
        if not filed or filed < cutoff:
            # recent is date-descending: once past the lookback window
            # nothing later in the list can qualify either.
            if filed and filed < cutoff:
                break
            continue
        acc = (accs[i] if i < len(accs) else "").replace("-", "")
        doc = docs[i] if i < len(docs) else ""
        url = ("https://www.sec.gov/Archives/edgar/data/%d/%s/%s"
               % (cik, acc, doc)) if acc and doc else \
            "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
        name = w["name"] or (data or {}).get("name") or w["ticker"]
        return {
            "tag": "公告",
            "source": "SEC EDGAR",
            "ticker": w["ticker"],
            "title": "%s（%s）提交 %s" % (name, w["ticker"], form),
            "url": url,
            "time": filed,
        }
    return None


# ---------------------------------------------------------------- compose

def _parse_time(value):
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def compose(edgar_items, matched_items, general_items):
    """Tier-ordered, deduped, time-descending inside each tier, capped."""
    out = []
    seen_titles = set()
    seen_urls = set()
    for tier in (edgar_items, matched_items, general_items):
        ordered = sorted(tier, key=lambda it: _parse_time(it.get("time")),
                         reverse=True)
        for it in ordered:
            key = re.sub(r"\s+", " ", (it.get("title") or "").strip().lower())
            url = it.get("url") or ""
            if not key or (key in seen_titles or url in seen_urls):
                continue
            seen_titles.add(key)
            seen_urls.add(url)
            out.append(it)
            if len(out) >= MAX_ITEMS:
                return out
    return out


def build_all(get_text=None, get_json=None, sleep=time.sleep, now=None):
    get_text = get_text or http_get
    now = now or datetime.now(timezone.utc)
    watched = load_watched()
    edgar = []
    try:
        edgar = fetch_edgar_items(watched, get_json=get_json, sleep=sleep,
                                  now=now)
    except Exception as exc:  # one source family must not kill the rest
        print("[news_fetch] EDGAR pass failed: " + repr(exc), file=sys.stderr)
    matched, general = [], []
    for source, url in CNBC_FEEDS + RTHK_FEEDS:
        try:
            items = parse_rss(get_text(url, RSS_UA), source)
        except Exception as exc:
            print("[news_fetch] RSS " + source + " failed: " + repr(exc),
                  file=sys.stderr)
            continue
        for it in items:
            if not it.get("time"):
                continue
            hit = title_matches(it["title"], watched)
            if hit:
                it = dict(it, ticker=hit)
                matched.append(it)
            elif source == "CNBC":
                general.append(it)
    return compose(edgar, matched, general)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="accepted for symmetry with risk_panels; "
                             "headlines always refresh")
    parser.parse_args()
    previous = None
    if OUT_PATH.exists():
        try:
            previous = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            previous = None
    items = build_all()
    now_utc = datetime.now(timezone.utc)
    hkt = now_utc.astimezone(pytz.timezone("Asia/Hong_Kong"))
    if items:
        payload = {
            "generated_at": now_utc.isoformat(),
            "generated_at_hkt": hkt.strftime("%Y-%m-%d %H:%M HKT"),
            "items": items,
        }
    elif previous and previous.get("items"):
        # Every source failed (or nothing qualified): keep last-good so
        # the box never blanks; the old generated_at stays, so the page
        # can honestly flag the box as stale.
        payload = dict(previous)
        payload["carried_over"] = True
        print("[news_fetch] no fresh items; carrying over last-good")
    else:
        payload = {
            "generated_at": now_utc.isoformat(),
            "generated_at_hkt": hkt.strftime("%Y-%m-%d %H:%M HKT"),
            "items": [],
        }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print("[news_fetch] wrote " + str(OUT_PATH) + " items: "
          + str(len(payload["items"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
