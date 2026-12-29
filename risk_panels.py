#!/usr/bin/env python3
"""Risk Panels builder — daily macro / sector risk panels for the dashboard.

Display-only layer: computes five standalone risk panels (yield curve,
credit spreads, breadth, sector rotation, index momentum) and writes
data/risk_panels.json for index.html to render. It NEVER feeds the ML
score, signal selection, the composite Correction Risk score, or emails.

Data sources (all free, no API key):
  - FRED series DGS10, DGS2, BAMLC0A0CM (IG OAS), BAMLH0A0HYM2 (HY OAS),
    BAMLH0A3HYC (CCC OAS), fetched mirror-first: fredgraph does not
    answer datacenter IPs (GitHub Actions and this VM both time out), so
    the primary route is the public fred-cache mirror on GitHub (the
    same auto-updated cache the AI credit monitor reads daily, cross-
    checked against govspending exports), with fredgraph as fallback.
    FRED lags ~2 business days; every panel carries its own as-of date
    and the UI labels it.
  - yfinance daily closes (same source as scanner.py): the 11 XL sector
    ETFs + SPY / QQQ / VTI / IWM / RSP.

Freshness guard: the scan workflow runs every ~30 minutes, but these are
daily series. If data/risk_panels.json was already generated for the
current New York date AND every panel is freshly ok, the script exits
without recomputing (use --force to override). Every panel is built
inside its own try/except: a failed source degrades that panel to
{"status": "pending"} for this run, but before writing, any pending
panel is replaced by the previous file's ok payload (last-good), so a
transient outage never erases good data from the page; the guard then
keeps retrying on later scans until the panel is freshly ok again.
"""

import argparse
import csv
import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytz

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "data" / "risk_panels.json"

SECTORS = [
    ("XLK", "科技"), ("XLF", "金融"), ("XLE", "能源"), ("XLV", "醫療"),
    ("XLI", "工業"), ("XLY", "非必需消費"), ("XLP", "必需消費"),
    ("XLB", "物料"), ("XLU", "公用"), ("XLRE", "房地產"), ("XLC", "通訊"),
]
INDICES = [
    ("SPY", "標普 500"), ("QQQ", "納指 100"),
    ("VTI", "全美市場"), ("IWM", "羅素 2000"),
]
FRED_IDS = ["DGS10", "DGS2", "BAMLC0A0CM", "BAMLH0A0HYM2", "BAMLH0A3HYC"]


# ---------------------------------------------------------------- fetchers

def parse_fred_csv(text, series_id):
    """Parse a fredgraph CSV body into [(date_str, float)] ascending.

    The date column header is "observation_date" on current FRED (older
    exports used "DATE"); take the first column positionally instead of
    trusting either name.
    """
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        if series_id not in row:
            continue
        raw = (row.get(series_id) or "").strip()
        if raw in ("", "."):
            continue
        try:
            date_str = next(iter(row.values())).strip()
            rows.append((date_str, float(raw)))
        except (StopIteration, ValueError):
            continue
    rows.sort(key=lambda r: r[0])
    return rows


FREDGRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={cosd}"
# Public fred-cache mirror (auto-updated; the same cache the AI credit
# monitor's daily job reads, cross-checked there against govspending
# exports). The files are byte-format identical to fredgraph CSV
# ("observation_date,<SERIES>" header), so parse_fred_csv handles both.
MIRROR_CSV_URL = ("https://raw.githubusercontent.com/vincizh/"
                  "market-fragility-dashboard/main/data/fred-cache/{sid}.csv")


def _fetch_series(url, series_id, backoff=(0, 5, 15)):
    """Fetch one CSV from url and parse it into [(date_str, float)].

    Retries with growing pauses (back-to-back retries against a stalling
    proxy just repeat the same failure inside the same stall). Raises the
    last error when every attempt fails or the body parses to no rows.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    last_exc = None
    for attempt in range(len(backoff)):
        if backoff[attempt]:
            time.sleep(backoff[attempt])
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                text = resp.read().decode("utf-8")
            rows = parse_fred_csv(text, series_id)
            if rows:
                return rows
            last_exc = ValueError("no rows parsed from " + url)
        except Exception as exc:  # transient network/proxy stalls: retry
            last_exc = exc
    raise last_exc


def fetch_fred(series_id, days=900):
    """Return [(date_str, float)] ascending for one FRED series.

    Mirror first: fredgraph does not answer datacenter IPs (GitHub
    Actions runners and this VM both stall to a 65s timeout), which left
    the two FRED panels living on last-good data. The mirror serves the
    same FRED series in the same CSV format; fredgraph stays as the
    fallback for networks where it does answer.
    """
    try:
        return _fetch_series(MIRROR_CSV_URL.format(sid=series_id), series_id)
    except Exception as exc:
        print("[risk_panels] mirror failed for " + series_id + ": " +
              repr(exc) + "; falling back to fredgraph", file=sys.stderr)
    cosd = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    return _fetch_series(FREDGRAPH_URL.format(sid=series_id, cosd=cosd),
                         series_id)


def fetch_closes(tickers, period="2y"):
    """Return {ticker: [(date_str, close)]} using yfinance daily closes."""
    import yfinance as yf

    df = yf.download(
        tickers, period=period, interval="1d",
        auto_adjust=False, progress=False, threads=True,
    )
    closes = {}
    close_frame = df["Close"] if "Close" in df else df
    for t in tickers:
        try:
            series = close_frame[t].dropna()
        except Exception:
            continue
        pts = [
            (idx.strftime("%Y-%m-%d"), float(val))
            for idx, val in series.items()
            if val and float(val) > 0
        ]
        if pts:
            closes[t] = pts
    return closes


# ------------------------------------------------------------ pure helpers

def sma(values, n):
    if len(values) < n or n <= 0:
        return None
    return sum(values[-n:]) / n


def change(values, n):
    """value[-1] - value[-1-n]; None when the series is too short."""
    if len(values) <= n:
        return None
    return values[-1] - values[-1 - n]


def pct_change(values, n):
    if len(values) <= n or values[-1 - n] == 0:
        return None
    return (values[-1] / values[-1 - n] - 1.0) * 100.0


def rsi(closes, period=14):
    """Wilder RSI on a close series; None when too short."""
    if len(closes) <= period:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def spread_series(dgs10, dgs2):
    """2s10s = DGS10 - DGS2 on common dates only. [(date, pct)] ascending."""
    m10 = dict(dgs10)
    m2 = dict(dgs2)
    common = sorted(set(m10) & set(m2))
    return [(d, m10[d] - m2[d]) for d in common]


def quadrant(ratio, mom):
    """RRG quadrant key from RS-Ratio / RS-Momentum (100 = benchmark line)."""
    if ratio >= 100 and mom >= 100:
        return "leading"
    if ratio >= 100 and mom < 100:
        return "weakening"
    if ratio < 100 and mom < 100:
        return "lagging"
    return "improving"


QUADRANT_ZH = {
    "leading": "領先", "improving": "改善中",
    "weakening": "轉弱", "lagging": "落後",
}


def rrg_points(weekly_rs):
    """JdK-style RS-Ratio / RS-Momentum from a weekly relative-strength series.

    RS-Ratio  = 100 * RS / SMA(RS, 10w)          (level vs its own trend)
    RS-Mom    = 100 + (RS-Ratio - RS-Ratio[-4w]) (is relative strength
                accelerating? A ratio-of-SMA momentum hovers at 100 and
                flips quadrants on noise, so the 4-week point change of
                the ratio is used instead.)
    Returns [(date, ratio, momentum)] for weeks where both are defined.
    """
    vals = [v for _, v in weekly_rs]
    dates = [d for d, _ in weekly_rs]
    ratios = []
    for i in range(len(vals)):
        base = sma(vals[: i + 1], 10) if i >= 9 else None
        ratios.append(100.0 * vals[i] / base if base else None)
    out = []
    for i in range(len(vals)):
        if ratios[i] is None or i < 13 or ratios[i - 4] is None:
            continue
        mom = 100.0 + (ratios[i] - ratios[i - 4])
        out.append((dates[i], round(ratios[i], 2), round(mom, 2)))
    return out


def block_closes(points, block=5):
    """Sample every `block` trading days, anchored on the latest close.

    Anchoring from the end keeps spacing uniform (ISO-week resampling
    leaves a 1-day stub week at the tail, which whipsaws the RRG point).
    """
    if len(points) <= block:
        return list(points)
    return points[::-1][::block][::-1]


def flow_sentence(sector_rows):
    """sector_rows: [{t, ratio, mom}] -> (flow_in, flow_out, sentence)."""
    scored = []
    for r in sector_rows:
        score = (r["ratio"] - 100.0) + (r["mom"] - 100.0)
        scored.append((score, r))
    ins = [r["t"] for s, r in sorted(scored, key=lambda x: -x[0])
           if r["mom"] >= 100 and s > 0][:3]
    outs = [r["t"] for s, r in sorted(scored, key=lambda x: x[0])
            if r["mom"] < 100 and s < 0][:3]
    if ins and outs:
        sentence = "錢正由 " + "、".join(outs) + " 流出，流入 " + "、".join(ins)
    elif ins:
        sentence = "資金流入 " + "、".join(ins) + "，未見明顯流出來源"
    elif outs:
        sentence = "資金流出 " + "、".join(outs) + "，未見明顯承接板塊"
    else:
        sentence = "板塊輪動未見明顯方向，資金未有大規模換馬"
    return ins, outs, sentence


def _round(x, nd=2):
    return None if x is None else round(float(x), nd)


# ------------------------------------------------------------------ panels

def build_yield_curve(fred):
    series = spread_series(fred["DGS10"], fred["DGS2"])
    if len(series) < 61:
        raise ValueError("2s10s series too short")
    vals = [v for _, v in series]
    cur = vals[-1]
    d10 = dict(fred["DGS10"])
    d2 = dict(fred["DGS2"])
    as_of = series[-1][0]
    if cur < 0:
        state, lamp = "inverted", "bad"
        conclusion = "2s10s 倒掛 " + format(cur, "+.2f") + "%，曲線在零軸之下，衰退警號未除"
    elif cur < 0.25:
        state, lamp = "flat", "warn"
        conclusion = ("2s10s 只剩 " + format(cur, "+.2f") +
                      "%，曲線偏平貼近零軸，未倒掛但緩衝好薄")
    else:
        state, lamp = "normal", "good"
        conclusion = "2s10s " + format(cur, "+.2f") + "%，曲線正常向上，斜率緩衝充足"
    return {
        "status": "ok", "as_of": as_of, "state": state, "lamp": lamp,
        "current_pct": _round(cur),
        "dgs10": _round(d10[as_of]), "dgs2": _round(d2[as_of]),
        "changes": {
            "d5": _round(change(vals, 5)), "d20": _round(change(vals, 20)),
            "d60": _round(change(vals, 60)),
        },
        "series": [{"d": d, "v": _round(v)} for d, v in series[-260:]],
        "conclusion": conclusion,
        "source": "FRED DGS10 − DGS2（同日相減）",
    }


def build_credit_spreads(fred):
    tiers_spec = [("IG", "BAMLC0A0CM"), ("HY", "BAMLH0A0HYM2"), ("CCC", "BAMLH0A3HYC")]
    tiers = {}
    as_of = None
    for name, sid in tiers_spec:
        rows = fred[sid]
        if len(rows) < 61:
            raise ValueError("spread series too short: " + sid)
        vals = [v * 100.0 for _, v in rows]  # OAS % -> bp
        tiers[name] = {
            "bp": _round(vals[-1], 0),
            "chg5": _round(change(vals, 5), 0), "chg20": _round(change(vals, 20), 0),
            "chg60": _round(change(vals, 60), 0),
            "series": [{"d": d, "v": _round(v * 100.0, 0)} for d, v in rows[-260:]],
        }
        as_of = rows[-1][0]
    hy = tiers["HY"]
    widening = (hy["chg20"] or 0) > 0
    direction = "擴闊" if widening else "收窄"
    if hy["bp"] >= 600:
        level, lamp = "高壓區", "bad"
    elif hy["bp"] >= 450:
        level, lamp = "偏高水平", "warn"
    else:
        level, lamp = "可控水平", "good"
    if widening and (hy["chg20"] or 0) >= 25:
        lamp = "warn" if lamp == "good" else lamp
    conclusion = ("高收益利差 " + format(int(hy["bp"])) + "bp 處於" + level +
                  "，近 20 日" + direction + " " + format(abs(int(hy["chg20"] or 0))) + "bp")
    return {
        "status": "ok", "as_of": as_of, "tiers": tiers, "lamp": lamp,
        "conclusion": conclusion,
        "source": "FRED OAS（BAML 系列），數據滯後約 2 個工作日",
    }


def build_breadth(closes):
    rows = []
    for t, name in SECTORS:
        pts = closes.get(t)
        if not pts or len(pts) < 200:
            continue
        vals = [v for _, v in pts]
        cur = vals[-1]
        s50 = sma(vals, 50)
        s200 = sma(vals, 200)
        rows.append({
            "t": t, "name": name,
            "dist50": _round((cur / s50 - 1) * 100, 1) if s50 else None,
            "dist200": _round((cur / s200 - 1) * 100, 1) if s200 else None,
            "ret1m": _round(pct_change(vals, 21), 1),
        })
    if len(rows) < 8:
        raise ValueError("breadth: too few sectors")
    n50 = sum(1 for r in rows if (r["dist50"] or -1) >= 0)
    n200 = sum(1 for r in rows if (r["dist200"] or -1) >= 0)
    p50 = round(n50 / len(rows) * 100)
    p200 = round(n200 / len(rows) * 100)
    rsp = closes.get("RSP")
    spy = closes.get("SPY")
    rel = None
    if rsp and spy:
        rel = _round((pct_change([v for _, v in rsp], 21) or 0) -
                     (pct_change([v for _, v in spy], 21) or 0), 2)
    lamp = "good" if p50 >= 60 else ("warn" if p50 >= 45 else "bad")
    health = "健康" if lamp == "good" else ("參差" if lamp == "warn" else "偏弱")
    conclusion = ("11 個板塊有 " + str(n50) + " 個企穩 50 日線（" + str(p50) +
                  "%），市寬" + health)
    return {
        "status": "ok",
        "as_of": closes["SPY"][-1][0] if closes.get("SPY") else rows[0]["t"],
        "above50_pct": p50, "above200_pct": p200,
        "above50_n": n50, "above200_n": n200, "count": len(rows),
        "rsp_rel_1m": rel, "sectors": rows, "lamp": lamp,
        "conclusion": conclusion,
        "source": "XL 板塊 ETF 日線 + RSP/SPY 廣度",
    }


def build_rotation(closes):
    spy_w = block_closes(closes["SPY"])
    spy_map = dict(spy_w)
    rows = []
    for t, name in SECTORS:
        pts = closes.get(t)
        if not pts:
            continue
        sec_w = block_closes(pts)
        rs = [(d, v / spy_map[d]) for d, v in sec_w if d in spy_map]
        if len(rs) < 40:
            continue
        pts_rrg = rrg_points(rs)
        if not pts_rrg:
            continue
        _, ratio, mom = pts_rrg[-1]
        rows.append({
            "t": t, "name": name, "ratio": ratio, "mom": mom,
            "quadrant": quadrant(ratio, mom),
            "quadrant_zh": QUADRANT_ZH[quadrant(ratio, mom)],
            "trail": [{"x": r, "y": m} for _, r, m in pts_rrg[-26:]],
        })
    if len(rows) < 8:
        raise ValueError("rotation: too few sectors")
    ins, outs, sentence = flow_sentence(rows)
    lead = sum(1 for r in rows if r["quadrant"] in ("leading", "improving"))
    lamp = "good" if lead >= 6 else ("warn" if lead >= 4 else "bad")
    return {
        "status": "ok", "as_of": closes["SPY"][-1][0],
        "sectors": rows, "flow_in": ins, "flow_out": outs, "lamp": lamp,
        "conclusion": sentence,
        "source": "XL 對 SPY 週線相對強弱（RRG，26 週軌跡）",
    }


def build_momentum(closes):
    rows = []
    for t, name in INDICES:
        pts = closes.get(t)
        if not pts or len(pts) < 200:
            continue
        vals = [v for _, v in pts]
        cur = vals[-1]

        def dist(n):
            s = sma(vals, n)
            return _round((cur / s - 1) * 100, 1) if s else None

        rows.append({
            "t": t, "name": name, "price": _round(cur),
            "dist20": dist(20), "dist50": dist(50), "dist200": dist(200),
            "ret1m": _round(pct_change(vals, 21), 1),
            "ret3m": _round(pct_change(vals, 63), 1),
            "ret6m": _round(pct_change(vals, 126), 1),
            "rsi": _round(rsi(vals), 0),
        })
    if len(rows) < len(INDICES):
        raise ValueError("momentum: indices missing")
    above = sum(1 for r in rows if (r["dist200"] or -1) >= 0)
    lamp = "good" if above == len(rows) else ("warn" if above >= 2 else "bad")
    if above == len(rows):
        conclusion = "四大指數全企 200 日線之上，中期動量保持向上"
    elif above == 0:
        conclusion = "四大指數全跌穿 200 日線，中期動量轉弱"
    else:
        conclusion = (str(len(rows)) + " 大指數有 " + str(above) +
                      " 個企穩 200 日線，動量分化")
    return {
        "status": "ok", "as_of": closes[rows[0]["t"]][-1][0],
        "indices": rows, "lamp": lamp, "conclusion": conclusion,
        "source": "指數 ETF 日線（SMA + RSI 14）",
    }


# --------------------------------------------------------------------- main

def merge_last_good(panels, previous):
    """Keep the previous ok payload for any panel that failed this run.

    A transient source outage (e.g. FRED stalling for one scan) must not
    erase yesterday's good panel: the old payload keeps its own as_of
    date, so the page shows dated data instead of "數據待更新". The
    carried panel is flagged so tests/logs can tell it apart.
    """
    if not previous:
        return panels
    prev_panels = previous.get("panels") or {}
    for key, panel in panels.items():
        if panel.get("status") == "ok":
            continue
        old = prev_panels.get(key) or {}
        if old.get("status") == "ok":
            kept = dict(old)
            kept["carried_over"] = True
            panels[key] = kept
    return panels


def all_panels_ok(payload):
    panels = (payload or {}).get("panels") or {}
    keys = ("yield_curve", "credit_spreads", "breadth", "rotation", "momentum")
    return all((panels.get(k) or {}).get("status") == "ok" for k in keys)


def should_skip(existing, ny_today):
    """Daily guard: skip only when today's file exists AND is fully healthy.

    The old guard keyed on the NY date alone, so one early-morning run
    that wrote pending panels locked the bad state in for the whole day.
    A panel carried over from last-good is healthy to display but not
    fresh: it must not lock the day either, so later scans keep retrying
    until the real source recovers.
    """
    if not existing or existing.get("generated_for_ny") != ny_today:
        return False
    if not all_panels_ok(existing):
        return False
    panels = existing.get("panels") or {}
    return not any((p or {}).get("carried_over") for p in panels.values())


def build_all(fred=None, closes=None, previous=None):
    if fred is None:
        fred = {}
        for sid in FRED_IDS:
            try:
                fred[sid] = fetch_fred(sid)
            except Exception as exc:  # one dead series must not kill the rest
                print("[risk_panels] FRED " + sid + " failed: " + repr(exc),
                      file=sys.stderr)
                fred[sid] = []
    if closes is None:
        tickers = [t for t, _ in SECTORS] + [t for t, _ in INDICES] + ["RSP"]
        try:
            closes = fetch_closes(sorted(set(tickers)))
        except Exception as exc:
            print("[risk_panels] price fetch failed: " + repr(exc), file=sys.stderr)
            closes = {}
    builders = [
        ("yield_curve", lambda: build_yield_curve(fred)),
        ("credit_spreads", lambda: build_credit_spreads(fred)),
        ("breadth", lambda: build_breadth(closes)),
        ("rotation", lambda: build_rotation(closes)),
        ("momentum", lambda: build_momentum(closes)),
    ]
    panels = {}
    for key, fn in builders:
        try:
            panels[key] = fn()
        except Exception as exc:  # degrade, never break the page
            print("[risk_panels] panel " + key + " failed: " + repr(exc), file=sys.stderr)
            panels[key] = {"status": "pending"}
    panels = merge_last_good(panels, previous)
    now_utc = datetime.now(timezone.utc)
    hkt = now_utc.astimezone(pytz.timezone("Asia/Hong_Kong"))
    return {
        "generated_at": now_utc.isoformat(),
        "generated_at_hkt": hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "generated_for_ny": now_utc.astimezone(
            pytz.timezone("America/New_York")).strftime("%Y-%m-%d"),
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="recompute even if today's file exists")
    args = parser.parse_args()
    ny_today = datetime.now(pytz.timezone("America/New_York")).strftime("%Y-%m-%d")
    existing = None
    if OUT_PATH.exists():
        try:
            existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = None
    if not args.force and should_skip(existing, ny_today):
        print("[risk_panels] already generated for NY " + ny_today + "; skipping")
        return 0
    payload = build_all(previous=existing)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    ok = [k for k, v in payload["panels"].items() if v.get("status") == "ok"]
    print("[risk_panels] wrote " + str(OUT_PATH) + " panels ok: " + ", ".join(ok))
    return 0


if __name__ == "__main__":
    sys.exit(main())
