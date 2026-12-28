#!/usr/bin/env python3
"""Full daily history files — since-IPO daily bars per covered ticker.

The dashboard's hero chart only receives the last 50 intraday bars via
data/signals.json, so its daily view has almost no price history. This
module writes one static file per covered ticker —
data/history/<ticker>.json — holding the FULL daily series since IPO
(yfinance period="max", interval="1d", same call signature as
scanner.py's daily download apart from the period, so the price basis
is identical; verified: max vs 1y closes agree on every overlapping
date for META / 0700.HK / AAPL). index.html fetches the file on demand
when the user opens the 1D view and slices it with range buttons.

Coverage is every ticker the UI can open: current signals UNION the
factors research list (data/factors.json). A name that is research-only
(0700.HK is the canonical case) still gets a file, so its 1D view never
404s into the 50-bar fallback. Files are NEVER deleted: a ticker that
leaves the coverage set keeps its last file on disk (it just stops
being refreshed), because the UI may still link to it.

Each bar mirrors the signals.json bars shape (idx/open/high/low/close/
vol/ema20/sma50) plus a "date" (YYYY-MM-DD). EMA20 / SMA50 are computed
over the complete series, never restarted per window. "vol" is the
bar's volume relative to its trailing 50-session mean (the RVol the
chart tooltip shows), so magnitudes stay comparable across decades.

Freshness guard (same pattern as risk_panels.py): a ticker whose file
already carries today's New York date is skipped, so repeat scans cost
near-zero time; a ticker with no file yet is always generated. Every
ticker is built inside its own try/except — a failed download keeps the
previous file and never breaks the scan. Display-only: this module
never feeds ML scoring, signal selection, or emails.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytz

ROOT = Path(__file__).resolve().parent
SIGNALS_PATH = ROOT / "data" / "signals.json"
FACTORS_PATH = ROOT / "data" / "factors.json"
HISTORY_DIR = ROOT / "data" / "history"


# ------------------------------------------------------------------ helpers

def history_filename(ticker):
    """Map a ticker to its history filename. Dots are kept (0700.HK ->
    0700.HK.json, BRK.B -> BRK.B.json); only path separators are tamed."""
    return ticker.replace("/", "_").replace("\\", "_") + ".json"


def ny_today():
    return datetime.now(pytz.timezone("America/New_York")).strftime("%Y-%m-%d")


def _round(x, nd=2):
    return round(float(x), nd)


def build_bars(df):
    """Single-ticker yfinance daily frame -> signals-compatible bar list.

    Rows with a missing/non-positive close are dropped (suspensions and
    placeholder rows). EMA20 seeds on the first close and SMA50 follows
    the scanner's convention (rolling window capped at the series
    length, head back-filled) — both over the FULL series. Volume is
    normalised by the trailing 50-session mean (min 1 session); a bar
    with missing volume falls back to 1.0, mirroring scanner bars.
    """
    import pandas as pd

    if df is None or len(df) == 0 or "Close" not in df.columns:
        return []
    df = df.copy()
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    if len(df) == 0:
        return []
    close = df["Close"].astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean()
    win = min(50, len(close))
    sma50 = close.rolling(win).mean().bfill()
    if "Volume" in df.columns:
        volume = df["Volume"].astype(float)
        vmean = volume.rolling(50, min_periods=1).mean()
    else:
        volume = None
        vmean = None
    bars = []
    for i, (idx, row) in enumerate(df.iterrows()):
        vol_ratio = 1.0
        if volume is not None:
            v = volume.iloc[i]
            m = vmean.iloc[i]
            if v == v and m == m and m > 0:  # NaN-safe
                vol_ratio = v / m
        bars.append({
            "idx": i,
            "date": idx.strftime("%Y-%m-%d"),
            "open": _round(row["Open"]) if row["Open"] == row["Open"] else _round(row["Close"]),
            "high": _round(row["High"]) if row["High"] == row["High"] else _round(row["Close"]),
            "low": _round(row["Low"]) if row["Low"] == row["Low"] else _round(row["Close"]),
            "close": _round(row["Close"]),
            "vol": _round(vol_ratio),
            "ema20": _round(ema20.iloc[i]),
            "sma50": _round(sma50.iloc[i]),
        })
    return bars


def extract_frame(raw, ticker):
    """Pull one ticker's OHLCV frame out of a group_by='ticker' download."""
    import pandas as pd

    if raw is None or len(raw) == 0:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker not in raw.columns.get_level_values(0):
            return None
        df = raw[ticker]
    else:
        df = raw
    if df is None or "Close" not in df.columns:
        return None
    return df


def fetch_daily_max(tickers):
    """Batch-download full daily history, mirroring scanner.py's daily
    call signature exactly apart from period='max'. Returns
    {ticker: DataFrame}; a failed batch degrades to per-ticker retries,
    and a failed ticker is simply absent from the result."""
    import yfinance as yf

    frames = {}
    try:
        raw = yf.download(
            tickers, period="max", interval="1d", group_by="ticker",
            threads=True, progress=False,
        )
        for tk in tickers:
            df = extract_frame(raw, tk)
            if df is not None and len(df) > 0:
                frames[tk] = df
    except Exception as exc:
        print("[history] batch download failed: " + repr(exc), file=sys.stderr)
    for tk in tickers:
        if tk in frames:
            continue
        try:
            raw = yf.download(
                [tk], period="max", interval="1d", group_by="ticker",
                threads=True, progress=False,
            )
            df = extract_frame(raw, tk)
            if df is not None and len(df) > 0:
                frames[tk] = df
        except Exception as exc:
            print("[history] download failed for " + tk + ": " + repr(exc),
                  file=sys.stderr)
    return frames


def load_signal_tickers():
    """Current signal tickers from data/signals.json, order-preserved."""
    try:
        data = json.loads(SIGNALS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    for sig in data.get("signals", []):
        tk = sig.get("ticker")
        if tk and tk not in out:
            out.append(tk)
    return out


def load_factors_tickers():
    """Research-list tickers from data/factors.json, order-preserved.

    factors.json is the dashboard's 149-stock research universe: every
    name in it can be opened in the UI, so every name needs a history
    file even when it is not a live signal."""
    try:
        data = json.loads(FACTORS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    for stock in data.get("stocks", []):
        tk = stock.get("ticker")
        if tk and tk not in out:
            out.append(tk)
    return out


def load_coverage_tickers():
    """Every ticker the UI can open: signals first, then factors-only
    names, order-preserved and de-duplicated. This is the refresh set;
    files for tickers outside it are left on disk untouched (never
    pruned), so a name that drops out of both lists keeps its history."""
    out = load_signal_tickers()
    for tk in load_factors_tickers():
        if tk not in out:
            out.append(tk)
    return out


def file_is_fresh(path, ny_date):
    """True when the file exists and was generated for this NY date."""
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        return existing.get("generated_for_ny") == ny_date
    except Exception:
        return False


def write_history_file(ticker, bars, ny_date):
    now_utc = datetime.now(timezone.utc)
    hkt = now_utc.astimezone(pytz.timezone("Asia/Hong_Kong"))
    payload = {
        "ticker": ticker,
        "generated_at": now_utc.isoformat(),
        "generated_at_hkt": hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "generated_for_ny": ny_date,
        "bar_count": len(bars),
        "bars": bars,
    }
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    path = HISTORY_DIR / history_filename(ticker)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


# --------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="regenerate even if today's files exist")
    args = parser.parse_args()
    ny_date = ny_today()
    tickers = load_coverage_tickers()
    if not tickers:
        print("[history] no coverage tickers found; nothing to do")
        return 0
    todo = [
        tk for tk in tickers
        if args.force
        or not file_is_fresh(HISTORY_DIR / history_filename(tk), ny_date)
    ]
    if not todo:
        print("[history] all " + str(len(tickers)) +
              " files already generated for NY " + ny_date + "; skipping")
        return 0
    frames = fetch_daily_max(todo)
    done, failed = [], []
    for tk in todo:
        try:
            bars = build_bars(frames.get(tk))
            if not bars:
                raise ValueError("no usable daily bars")
            write_history_file(tk, bars, ny_date)
            done.append(tk + "(" + str(len(bars)) + ")")
        except Exception as exc:  # keep the old file, never break the scan
            print("[history] " + tk + " failed: " + repr(exc), file=sys.stderr)
            failed.append(tk)
    print("[history] wrote " + str(len(done)) + " files: " + ", ".join(done))
    if failed:
        print("[history] kept previous files for: " + ", ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
