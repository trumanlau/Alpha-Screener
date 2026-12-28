#!/usr/bin/env python3
"""Unit tests for history_intraday.py + scanner.package_bars timestamps."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytz

import history_intraday as hi


def _frame(n=8, start="2026-12-21 09:30", tz="Asia/Hong_Kong", step_min=15):
    idx = pd.date_range(start=start, periods=n, freq=str(step_min) + "min", tz=tz)
    base = 100.0
    return pd.DataFrame(
        {
            "Open": [base + i for i in range(n)],
            "High": [base + i + 1.0 for i in range(n)],
            "Low": [base + i - 1.0 for i in range(n)],
            "Close": [base + i + 0.5 for i in range(n)],
            "Volume": [1000 * (i + 1) for i in range(n)],
        },
        index=idx,
    )


# ------------------------------------------------------------ raw rows / ts

def test_rows_keep_real_timestamps():
    df = _frame()
    rows = hi.rows_from_frame(df)
    assert len(rows) == len(df)
    expect0 = int(df.index[0].timestamp())
    assert rows[0]["ts"] == expect0
    assert [r["ts"] for r in rows] == sorted(r["ts"] for r in rows)
    assert all(rows[i + 1]["ts"] - rows[i]["ts"] == 900 for i in range(len(rows) - 1))
    assert rows[3]["close"] == 103.5 and rows[3]["volume"] == 4000


def test_rows_drop_bad_closes():
    df = _frame()
    df.iloc[2, df.columns.get_loc("Close")] = float("nan")
    df.iloc[4, df.columns.get_loc("Close")] = -5.0
    rows = hi.rows_from_frame(df)
    assert len(rows) == len(df) - 2


def test_bars_carry_ts_and_indicators():
    rows = hi.rows_from_frame(_frame(60))
    bars = hi.bars_from_rows(rows)
    assert len(bars) == 60
    assert bars[0]["ts"] == rows[0]["ts"] and bars[-1]["ts"] == rows[-1]["ts"]
    assert all(b["ema20"] > 0 and b["sma50"] > 0 for b in bars)
    assert bars[-1]["vol"] > 0


# ------------------------------------------------------------------ 1H agg

def test_aggregate_1h_groups_four_15m():
    rows = hi.rows_from_frame(_frame(8))  # 09:30..11:15 HKT, no gaps
    agg = hi.aggregate_1h_rows(rows)
    assert len(agg) == 2
    first = agg[0]
    assert first["ts"] == rows[0]["ts"]  # session-anchored at 09:30
    assert first["open"] == rows[0]["open"]
    assert first["close"] == rows[3]["close"]
    assert first["high"] == max(r["high"] for r in rows[:4])
    assert first["low"] == min(r["low"] for r in rows[:4])
    assert first["volume"] == sum(r["volume"] for r in rows[:4])


def test_aggregate_1h_keeps_partial_hour():
    rows = hi.rows_from_frame(_frame(6))  # second chunk has only 2 bars
    agg = hi.aggregate_1h_rows(rows)
    assert len(agg) == 2
    assert agg[1]["volume"] == rows[4]["volume"] + rows[5]["volume"]


def test_aggregate_1h_breaks_chunk_on_gap():
    rows = hi.rows_from_frame(_frame(4))
    later = hi.rows_from_frame(_frame(4, start="2026-12-21 13:00"))
    agg = hi.aggregate_1h_rows(rows + later)  # lunch gap between the two
    assert len(agg) == 2
    assert agg[1]["ts"] == later[0]["ts"]


def test_build_timeframes_shapes():
    rows15 = hi.rows_from_frame(_frame(40))
    rows5 = hi.rows_from_frame(_frame(120, step_min=5))
    tfs = hi.build_timeframes(rows15, rows5)
    assert set(tfs) == {"15m", "1H", "5m"}
    assert len(tfs["15m"]) == 40 and len(tfs["5m"]) == 120
    assert len(tfs["1H"]) == 10
    assert hi.build_timeframes([], []) == {}


# ------------------------------------------------------- merge / fail-safe

def test_merge_carries_missing_timeframe():
    fresh = {"15m": [{"ts": 1}], "1H": [{"ts": 1}]}
    existing = {"timeframes": {"15m": [{"ts": 9}], "5m": [{"ts": 9}]}}
    merged = hi.merge_timeframes(fresh, existing)
    assert merged["15m"] == [{"ts": 1}]        # fresh wins
    assert merged["5m"] == [{"ts": 9}]         # missing tf carried over
    assert hi.merge_timeframes(fresh, None) == fresh


def test_write_read_roundtrip(tmp_path=None):
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        orig = hi.INTRADAY_DIR
        hi.INTRADAY_DIR = Path(td)
        try:
            tfs = hi.build_timeframes(hi.rows_from_frame(_frame(20)), [])
            hi.write_intraday_file("TEST", tfs)
            back = hi.read_existing("TEST")
            assert back["ticker"] == "TEST"
            assert back["timeframes"]["15m"]["bar_count"] == 20
            assert back["timeframes"]["15m"]["bars"][0]["ts"] > 0
        finally:
            hi.INTRADAY_DIR = orig


def test_refresh_failure_keeps_previous_file():
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        orig = hi.INTRADAY_DIR
        hi.INTRADAY_DIR = Path(td)
        try:
            tfs = hi.build_timeframes(hi.rows_from_frame(_frame(20)), [])
            hi.write_intraday_file("KEEP", tfs)
            before = (Path(td) / "KEEP.json").read_text(encoding="utf-8")
            try:
                hi.refresh_ticker("KEEP", {}, {})  # no frames -> must raise
                raise AssertionError("expected refresh to fail")
            except ValueError:
                pass
            after = (Path(td) / "KEEP.json").read_text(encoding="utf-8")
            assert before == after  # untouched
        finally:
            hi.INTRADAY_DIR = orig


# ------------------------------------------------- scanner packaging keeps ts

def test_scanner_package_bars_keeps_timestamps():
    import scanner

    df = _frame(50, tz="America/New_York")
    df["ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["sma50"] = df["Close"].rolling(50).mean().bfill()
    payload = scanner.package_bars(df)
    assert len(payload) == 50
    assert payload[0]["ts"] == int(df.index[0].timestamp())
    assert payload[-1]["ts"] == int(df.index[-1].timestamp())
    assert all(payload[i + 1]["ts"] - payload[i]["ts"] == 900 for i in range(49))
    assert payload[0]["open"] == 100.0 and payload[0]["close"] == 100.5


# --------------------------------------------------------------- coverage

def test_load_coverage_tickers_is_signals_union_factors():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig_s, orig_f = hi.SIGNALS_PATH, hi.FACTORS_PATH
        sp = Path(td) / "signals.json"
        sp.write_text(json.dumps({"signals": [{"ticker": "META"}]}),
                      encoding="utf-8")
        fp = Path(td) / "factors.json"
        fp.write_text(json.dumps({"stocks": [{"ticker": "0700.HK"},
                                             {"ticker": "META"},
                                             {"ticker": "9988.HK"}]}),
                      encoding="utf-8")
        hi.SIGNALS_PATH, hi.FACTORS_PATH = sp, fp
        try:
            assert hi.load_coverage_tickers() == ["META", "0700.HK", "9988.HK"]
        finally:
            hi.SIGNALS_PATH, hi.FACTORS_PATH = orig_s, orig_f


def test_select_refresh_tickers_gates_factors_by_age():
    import os
    import time
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig = hi.INTRADAY_DIR
        hi.INTRADAY_DIR = Path(td)
        try:
            now = time.time()
            fresh = Path(td) / "FRESH.json"
            fresh.write_text("{}", encoding="utf-8")
            os.utime(fresh, (now, now))
            stale = Path(td) / "STALE.json"
            stale.write_text("{}", encoding="utf-8")
            old = now - hi.FACTORS_REFRESH_SECONDS - 60
            os.utime(stale, (old, old))
            todo = hi.select_refresh_tickers(
                ["SIG"], ["SIG", "FRESH", "STALE", "MISSING"])
            # signal always; fresh factors file skipped; stale + missing due
            assert todo == ["SIG", "STALE", "MISSING"]
        finally:
            hi.INTRADAY_DIR = orig


def test_main_refreshes_signals_and_due_factors_and_keeps_files():
    """main() must refresh signals + due factors-only names, skip fresh
    factors files, and leave an out-of-coverage file byte-for-byte
    untouched (never prune)."""
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig = (hi.SIGNALS_PATH, hi.FACTORS_PATH, hi.INTRADAY_DIR,
                hi.fetch_intraday, hi.refresh_ticker, sys.argv)
        sp = Path(td) / "signals.json"
        sp.write_text(json.dumps({"signals": [{"ticker": "SIG"}]}),
                      encoding="utf-8")
        fp = Path(td) / "factors.json"
        fp.write_text(json.dumps({"stocks": [{"ticker": "FRESH"},
                                             {"ticker": "DUE"}]}),
                      encoding="utf-8")
        idir = Path(td) / "intraday"
        idir.mkdir()
        (idir / "FRESH.json").write_text("{}", encoding="utf-8")
        sentinel = idir / "OLD.json"
        sentinel.write_text('{"keep": true}', encoding="utf-8")
        refreshed = []
        hi.SIGNALS_PATH, hi.FACTORS_PATH, hi.INTRADAY_DIR = sp, fp, idir
        hi.fetch_intraday = lambda tickers, interval: {}
        hi.refresh_ticker = lambda tk, a, b: refreshed.append(tk) or {"15m": 1}
        sys.argv = ["history_intraday"]
        try:
            assert hi.main() == 0
        finally:
            (hi.SIGNALS_PATH, hi.FACTORS_PATH, hi.INTRADAY_DIR,
             hi.fetch_intraday, hi.refresh_ticker, sys.argv) = orig
        assert refreshed == ["SIG", "DUE"]  # FRESH skipped by the age gate
        assert sentinel.read_text(encoding="utf-8") == '{"keep": true}'


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("[OK]", fn.__name__)
    print(str(len(fns)) + " tests passed")
