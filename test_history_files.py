#!/usr/bin/env python3
"""Unit tests for history_files.py — bar building, guard, filename map."""

import json
from pathlib import Path

import pandas as pd

import history_files as hf


def _frame(n, start="2020-01-02", base=100.0, vol=1_000_000):
    idx = pd.bdate_range(start=start, periods=n)
    closes = [base + i * 0.5 for i in range(n)]
    return pd.DataFrame(
        {
            "Open": [c - 0.2 for c in closes],
            "High": [c + 0.3 for c in closes],
            "Low": [c - 0.4 for c in closes],
            "Close": closes,
            "Volume": [vol] * n,
        },
        index=idx,
    )


# ------------------------------------------------------------ filename map

def test_history_filename_keeps_dots():
    assert hf.history_filename("0700.HK") == "0700.HK.json"
    assert hf.history_filename("BRK.B") == "BRK.B.json"
    assert hf.history_filename("AAPL") == "AAPL.json"
    assert hf.history_filename("META") == "META.json"


def test_history_filename_tames_separators():
    assert hf.history_filename("ABC/D") == "ABC_D.json"
    assert "/" not in hf.history_filename("ABC/D")
    assert "\\" not in hf.history_filename("ABC\\D")


# -------------------------------------------------------------- bar format

def test_build_bars_shape_and_dates():
    bars = hf.build_bars(_frame(80))
    assert len(bars) == 80
    assert bars[0]["idx"] == 0 and bars[-1]["idx"] == 79
    assert bars[0]["date"] == "2020-01-02"
    dates = [b["date"] for b in bars]
    assert dates == sorted(dates), "dates must ascend"
    for b in bars:
        assert set(b) == {"idx", "date", "open", "high", "low",
                          "close", "vol", "ema20", "sma50"}
        assert b["high"] >= b["close"] >= b["low"]


def test_build_bars_ema_sma_match_full_series():
    df = _frame(120)
    bars = hf.build_bars(df)
    close = df["Close"].astype(float)
    ema = close.ewm(span=20, adjust=False).mean()
    sma = close.rolling(50).mean()
    for i in (0, 19, 49, 50, 119):
        assert abs(bars[i]["ema20"] - round(float(ema.iloc[i]), 2)) < 1e-9
    for i in (49, 50, 119):
        assert abs(bars[i]["sma50"] - round(float(sma.iloc[i]), 2)) < 1e-9
    # EMA must be a true full-series EMA: bar 30 already reflects bars 0..30,
    # so it sits above the plain close mean of the first 31 bars' start point
    # and below the latest close in a steady uptrend.
    assert bars[0]["close"] < bars[30]["ema20"] < bars[30]["close"]


def test_build_bars_sma50_head_is_backfilled_not_nan():
    bars = hf.build_bars(_frame(60))
    assert all(b["sma50"] == b["sma50"] for b in bars)  # no NaN anywhere
    assert bars[0]["sma50"] == bars[49]["sma50"]


def test_build_bars_drops_nan_and_nonpositive_closes():
    df = _frame(30)
    df.iloc[5, df.columns.get_loc("Close")] = float("nan")
    df.iloc[7, df.columns.get_loc("Close")] = 0.0
    bars = hf.build_bars(df)
    assert len(bars) == 28
    assert all(b["close"] > 0 for b in bars)


def test_build_bars_volume_is_trailing_relative():
    df = _frame(100, vol=1_000_000)
    df.iloc[99, df.columns.get_loc("Volume")] = 3_000_000  # 3x spike
    bars = hf.build_bars(df)
    assert bars[50]["vol"] == 1.0
    assert bars[99]["vol"] > 2.5  # spike vs trailing 50-session mean


def test_build_bars_missing_volume_column_falls_back():
    df = _frame(20).drop(columns=["Volume"])
    bars = hf.build_bars(df)
    assert len(bars) == 20 and all(b["vol"] == 1.0 for b in bars)


def test_build_bars_empty_inputs():
    assert hf.build_bars(None) == []
    assert hf.build_bars(pd.DataFrame()) == []
    assert hf.build_bars(_frame(0)) == []


# ------------------------------------------------------------------- guard

def test_file_is_fresh_only_for_same_ny_date(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "META.json"
        p.write_text(json.dumps({"generated_for_ny": "2026-12-27"}),
                     encoding="utf-8")
        assert hf.file_is_fresh(p, "2026-12-27") is True
        assert hf.file_is_fresh(p, "2026-12-28") is False
        assert hf.file_is_fresh(Path(td) / "NOPE.json", "2026-12-27") is False
        bad = Path(td) / "BAD.json"
        bad.write_text("not json", encoding="utf-8")
        assert hf.file_is_fresh(bad, "2026-12-27") is False


def test_write_then_fresh_roundtrip():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig = hf.HISTORY_DIR
        hf.HISTORY_DIR = Path(td)
        try:
            bars = hf.build_bars(_frame(60))
            path = hf.write_history_file("0700.HK", bars, "2026-12-27")
            assert path.name == "0700.HK.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            assert payload["ticker"] == "0700.HK"
            assert payload["bar_count"] == 60
            assert payload["bars"][-1]["date"] == bars[-1]["date"]
            assert hf.file_is_fresh(path, "2026-12-27") is True
        finally:
            hf.HISTORY_DIR = orig


# -------------------------------------------------------------- extraction

def test_extract_frame_grouped_download():
    idx = pd.bdate_range("2024-01-02", periods=3)
    cols = pd.MultiIndex.from_product([["META", "AAPL"],
                                       ["Open", "High", "Low", "Close", "Volume"]])
    raw = pd.DataFrame(1.0, index=idx, columns=cols)
    df = hf.extract_frame(raw, "META")
    assert df is not None and list(df.columns)[3] == "Close"
    assert hf.extract_frame(raw, "TSLA") is None
    assert hf.extract_frame(None, "META") is None
    assert hf.extract_frame(pd.DataFrame(), "META") is None


def test_load_signal_tickers_dedupes_and_preserves_order():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig = hf.SIGNALS_PATH
        p = Path(td) / "signals.json"
        p.write_text(json.dumps({"signals": [
            {"ticker": "META"}, {"ticker": "0700.HK"}, {"ticker": "META"},
            {"ticker": "AAPL"}, {"nope": 1},
        ]}), encoding="utf-8")
        hf.SIGNALS_PATH = p
        try:
            assert hf.load_signal_tickers() == ["META", "0700.HK", "AAPL"]
        finally:
            hf.SIGNALS_PATH = orig


# --------------------------------------------------------------- coverage

def test_load_factors_tickers_reads_stocks():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig = hf.FACTORS_PATH
        p = Path(td) / "factors.json"
        p.write_text(json.dumps({"stocks": [
            {"ticker": "0700.HK"}, {"ticker": "AAPL"}, {"ticker": "0700.HK"},
            {"nope": 1},
        ]}), encoding="utf-8")
        hf.FACTORS_PATH = p
        try:
            assert hf.load_factors_tickers() == ["0700.HK", "AAPL"]
        finally:
            hf.FACTORS_PATH = orig


def test_load_coverage_tickers_is_signals_union_factors():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig_s, orig_f = hf.SIGNALS_PATH, hf.FACTORS_PATH
        sp = Path(td) / "signals.json"
        sp.write_text(json.dumps({"signals": [{"ticker": "META"},
                                              {"ticker": "0700.HK"}]}),
                      encoding="utf-8")
        fp = Path(td) / "factors.json"
        fp.write_text(json.dumps({"stocks": [{"ticker": "0700.HK"},
                                             {"ticker": "AAPL"},
                                             {"ticker": "9988.HK"}]}),
                      encoding="utf-8")
        hf.SIGNALS_PATH, hf.FACTORS_PATH = sp, fp
        try:
            # signals first (in order), then factors-only names; the
            # overlap (0700.HK) appears once.
            assert hf.load_coverage_tickers() == ["META", "0700.HK",
                                                  "AAPL", "9988.HK"]
        finally:
            hf.SIGNALS_PATH, hf.FACTORS_PATH = orig_s, orig_f


def test_main_writes_coverage_and_never_deletes_files():
    """A history file for a ticker outside the coverage set must survive
    a main() run byte-for-byte (no pruning), while coverage names —
    including factors-only ones — get written."""
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        orig_s, orig_f, orig_d = hf.SIGNALS_PATH, hf.FACTORS_PATH, hf.HISTORY_DIR
        orig_fetch, orig_argv = hf.fetch_daily_max, sys.argv
        sp = Path(td) / "signals.json"
        sp.write_text(json.dumps({"signals": [{"ticker": "META"}]}),
                      encoding="utf-8")
        fp = Path(td) / "factors.json"
        fp.write_text(json.dumps({"stocks": [{"ticker": "0700.HK"}]}),
                      encoding="utf-8")
        hdir = Path(td) / "history"
        hdir.mkdir()
        sentinel = hdir / "OLD.json"
        sentinel.write_text('{"ticker": "OLD", "keep": true}',
                            encoding="utf-8")
        hf.SIGNALS_PATH, hf.FACTORS_PATH, hf.HISTORY_DIR = sp, fp, hdir
        hf.fetch_daily_max = lambda tickers: {tk: _frame(30)
                                              for tk in tickers}
        sys.argv = ["history_files"]
        try:
            assert hf.main() == 0
        finally:
            hf.SIGNALS_PATH, hf.FACTORS_PATH, hf.HISTORY_DIR = orig_s, orig_f, orig_d
            hf.fetch_daily_max, sys.argv = orig_fetch, orig_argv
        assert sentinel.read_text(encoding="utf-8") == \
            '{"ticker": "OLD", "keep": true}'  # untouched, never pruned
        assert (hdir / "META.json").exists()
        assert (hdir / "0700.HK.json").exists()  # factors-only name covered


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("[OK]", fn.__name__)
    print(str(len(fns)) + " tests passed")
