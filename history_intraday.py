#!/usr/bin/env python3
"""Intraday history files — 60 days of real 5m / 15m / 1H bars per ticker.

data/signals.json only carries the last 50 timestamp-less 15m candles, so
the dashboard's intraday views had almost no real history (and its 5m /
1H views were frontend-generated). This module writes one static file
per current signal ticker — data/history_intraday/<ticker>.json —
holding the full intraday series yfinance serves: period="60d" at
interval="15m" and interval="5m" (60 days is yfinance's intraday cap),
plus a 1H series aggregated from the 15m bars. Every bar carries its
real epoch timestamp ("ts"), so the chart draws a true time axis in the
market's own timezone instead of counting backwards from "now".

Coverage is every ticker the UI can open: current signals UNION the
factors research list (data/factors.json), so a research-only name
(0700.HK is the canonical case) never 404s into generated bars. Signal
tickers refresh on every scan (intraday data goes stale within
minutes); factors-only names refresh when their file is missing or
older than FACTORS_REFRESH_SECONDS, which bounds the per-scan cost of
the wider universe. Files are NEVER deleted: a ticker that leaves the
coverage set keeps its last file on disk untouched. Every ticker is
built inside its own try/except — a failed download keeps the previous
file (and any timeframe the new download missed is carried over from
it), so this module never breaks the scan.
Display-only: it never feeds ML scoring, signal selection, or emails.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytz

ROOT = Path(__file__).resolve().parent
SIGNALS_PATH = ROOT / "data" / "signals.json"
FACTORS_PATH = ROOT / "data" / "factors.json"
INTRADAY_DIR = ROOT / "data" / "history_intraday"

PERIOD = "60d"

# Factors-only (research) names do not need per-scan intraday refresh;
# re-download them when the file is missing or older than this.
FACTORS_REFRESH_SECONDS = 90 * 60


# ------------------------------------------------------------------ helpers

def intraday_filename(ticker):
    """Same mapping as history_files: dots kept, separators tamed."""
    return ticker.replace("/", "_").replace("\\", "_") + ".json"


def _round(x, nd=2):
    return round(float(x), nd)


def rows_from_frame(df):
    """Single-ticker yfinance intraday frame -> raw rows ascending.

    Raw row: {ts, open, high, low, close, volume} with real epoch
    seconds from the frame's tz-aware index. Rows with a missing or
    non-positive close are dropped (placeholder / halt rows).
    """
    if df is None or len(df) == 0 or "Close" not in df.columns:
        return []
    rows = []
    for ts, row in df.iterrows():
        try:
            close = float(row["Close"])
        except (TypeError, ValueError):
            continue
        if close != close or close <= 0:
            continue
        try:
            epoch = int(ts.timestamp())
        except Exception:
            continue

        def _f(name):
            try:
                v = float(row[name])
            except (TypeError, ValueError):
                return close
            return close if v != v else v

        vol = 0.0
        if "Volume" in df.columns:
            try:
                v = float(row["Volume"])
                vol = 0.0 if v != v else v
            except (TypeError, ValueError):
                vol = 0.0
        rows.append({
            "ts": epoch,
            "open": _f("Open"), "high": _f("High"), "low": _f("Low"),
            "close": close, "volume": vol,
        })
    rows.sort(key=lambda r: r["ts"])
    return rows


def bars_from_rows(rows):
    """Raw rows -> chart bars with indicators over the FULL series.

    Mirrors the signals.json / daily-history bar shape (idx/open/high/
    low/close/vol/ema20/sma50) plus "ts" (epoch seconds) and "volume"
    (raw shares). "vol" is the bar's volume relative to its trailing
    50-bar mean — the RVol the rest of the dashboard uses — so magnitudes
    stay comparable with the other views.
    """
    bars = []
    ema = None
    k = 2.0 / 21.0
    closes = [r["close"] for r in rows]
    vols = [r["volume"] for r in rows]
    for i, r in enumerate(rows):
        ema = r["close"] if ema is None else r["close"] * k + ema * (1 - k)
        win = closes[max(0, i - 49): i + 1]
        sma = sum(win) / len(win)
        vwin = vols[max(0, i - 49): i + 1]
        vmean = sum(vwin) / len(vwin)
        ratio = (r["volume"] / vmean) if vmean > 0 else 1.0
        bars.append({
            "idx": i,
            "ts": r["ts"],
            "open": _round(r["open"]), "high": _round(r["high"]),
            "low": _round(r["low"]), "close": _round(r["close"]),
            "vol": _round(ratio), "volume": int(r["volume"]),
            "ema20": _round(ema), "sma50": _round(sma),
        })
    return bars


def aggregate_1h_rows(rows15):
    """Aggregate 15m raw rows into 1H raw rows, session-anchored.

    Bars are chunked in consecutive groups of four, with a new chunk
    starting after any time gap (lunch break, overnight) — so the first
    1H bar of a session covers e.g. 09:30–10:30 exactly as the market's
    own 1H candles do, instead of splitting on the clock hour (09:30
    opens would otherwise leak into a phantom 09:00 bucket).
    """
    out = []
    cur = None
    prev_ts = None
    for r in rows15:
        gap = prev_ts is not None and (r["ts"] - prev_ts) > 900
        if cur is None or gap or cur["_n"] >= 4:
            cur = {
                "ts": r["ts"], "open": r["open"], "high": r["high"],
                "low": r["low"], "close": r["close"], "volume": r["volume"],
                "_n": 1,
            }
            out.append(cur)
        else:
            cur["high"] = max(cur["high"], r["high"])
            cur["low"] = min(cur["low"], r["low"])
            cur["close"] = r["close"]
            cur["volume"] += r["volume"]
            cur["_n"] += 1
        prev_ts = r["ts"]
    for b in out:
        b.pop("_n", None)
    return out


def build_timeframes(rows15, rows5):
    """Assemble the {tf: bars} payload from fresh downloads (any may be
    empty; empty timeframes are simply absent so the caller can carry
    the previous file's copy over)."""
    out = {}
    if rows15:
        out["15m"] = bars_from_rows(rows15)
        out["1H"] = bars_from_rows(aggregate_1h_rows(rows15))
    if rows5:
        out["5m"] = bars_from_rows(rows5)
    return out


def extract_frame(raw, ticker):
    """Pull one ticker's frame out of a group_by='ticker' download."""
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


def fetch_intraday(tickers, interval):
    """Batch-download one intraday interval for all tickers; a failed
    batch degrades to per-ticker retries, a failed ticker is absent."""
    import yfinance as yf

    frames = {}
    try:
        raw = yf.download(
            tickers, period=PERIOD, interval=interval, group_by="ticker",
            threads=True, progress=False,
        )
        for tk in tickers:
            df = extract_frame(raw, tk)
            if df is not None and len(df) > 0:
                frames[tk] = df
    except Exception as exc:
        print("[history_intraday] batch " + interval + " failed: " + repr(exc),
              file=sys.stderr)
    for tk in tickers:
        if tk in frames:
            continue
        try:
            raw = yf.download(
                [tk], period=PERIOD, interval=interval, group_by="ticker",
                threads=True, progress=False,
            )
            df = extract_frame(raw, tk)
            if df is not None and len(df) > 0:
                frames[tk] = df
        except Exception as exc:
            print("[history_intraday] " + interval + " failed for " + tk +
                  ": " + repr(exc), file=sys.stderr)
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
    """Research-list tickers from data/factors.json, order-preserved."""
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
    names, order-preserved and de-duplicated. Files for tickers outside
    this set are left on disk untouched (never pruned)."""
    out = load_signal_tickers()
    for tk in load_factors_tickers():
        if tk not in out:
            out.append(tk)
    return out


def file_age_seconds(path):
    """Seconds since the file was last written; inf when it is absent."""
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return float("inf")


def select_refresh_tickers(signal_tickers, coverage_tickers):
    """This run's refresh set. Signals always refresh (their intraday
    bars go stale within minutes); factors-only names refresh only when
    their file is missing or older than FACTORS_REFRESH_SECONDS, so
    widening coverage to the full research list does not turn every
    30-minute scan into a 164-name intraday download."""
    todo = list(signal_tickers)
    seen = set(todo)
    for tk in coverage_tickers:
        if tk in seen:
            continue
        seen.add(tk)
        path = INTRADAY_DIR / intraday_filename(tk)
        if file_age_seconds(path) >= FACTORS_REFRESH_SECONDS:
            todo.append(tk)
    return todo


def read_existing(ticker):
    path = INTRADAY_DIR / intraday_filename(ticker)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def merge_timeframes(fresh, existing):
    """Fresh timeframes win; any timeframe the fresh download missed is
    carried over from the previous file so one bad interval fetch never
    shrinks what the dashboard can show."""
    merged = dict(fresh)
    if existing:
        for tf, bars in (existing.get("timeframes") or {}).items():
            if tf not in merged and bars:
                merged[tf] = bars
    return merged


def write_intraday_file(ticker, timeframes):
    now_utc = datetime.now(timezone.utc)
    hkt = now_utc.astimezone(pytz.timezone("Asia/Hong_Kong"))
    payload = {
        "ticker": ticker,
        "generated_at": now_utc.isoformat(),
        "generated_at_hkt": hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "timeframes": {
            tf: {"bar_count": len(bars), "bars": bars}
            for tf, bars in sorted(timeframes.items())
        },
    }
    INTRADAY_DIR.mkdir(parents=True, exist_ok=True)
    path = INTRADAY_DIR / intraday_filename(ticker)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def refresh_ticker(ticker, frames15, frames5):
    """Build + write one ticker's file. Returns bar counts or raises;
    the caller keeps the previous file when this raises."""
    rows15 = rows_from_frame(frames15.get(ticker))
    rows5 = rows_from_frame(frames5.get(ticker))
    fresh = build_timeframes(rows15, rows5)
    if not fresh:
        raise ValueError("no usable intraday bars")
    merged = merge_timeframes(fresh, read_existing(ticker))
    write_intraday_file(ticker, merged)
    return {tf: len(bars) for tf, bars in sorted(merged.items())}


# --------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    tickers = select_refresh_tickers(load_signal_tickers(),
                                      load_coverage_tickers())
    if not tickers:
        print("[history_intraday] nothing due for refresh; nothing to do")
        return 0
    frames15 = fetch_intraday(tickers, "15m")
    frames5 = fetch_intraday(tickers, "5m")
    done, failed = [], []
    for tk in tickers:
        try:
            counts = refresh_ticker(tk, frames15, frames5)
            done.append(tk + "(" + ",".join(
                tf + ":" + str(n) for tf, n in counts.items()) + ")")
        except Exception as exc:  # keep the old file, never break the scan
            print("[history_intraday] " + tk + " failed: " + repr(exc),
                  file=sys.stderr)
            failed.append(tk)
    print("[history_intraday] wrote " + str(len(done)) + " files: " +
          ", ".join(done))
    if failed:
        print("[history_intraday] kept previous files for: " + ", ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
