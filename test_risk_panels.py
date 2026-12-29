#!/usr/bin/env python3
"""Unit tests for risk_panels.py — pure computation + degradation paths."""

import math
from datetime import datetime, timedelta

import risk_panels as rp


def _dates(n, start="2024-01-02"):
    d0 = datetime.strptime(start, "%Y-%m-%d")
    out, d = [], d0
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)
    return out


def _series(n, fn, start="2024-01-02"):
    return [(d, fn(i)) for i, d in enumerate(_dates(n, start))]


# ------------------------------------------------------------- spread (2s10s)

def test_spread_series_uses_common_dates_only():
    d10 = _series(10, lambda i: 5.0)
    d2 = _series(8, lambda i: 4.5, start="2024-01-04")  # shifted calendar
    out = rp.spread_series(d10, d2)
    assert out, "expected overlapping dates"
    assert all(abs(v - 0.5) < 1e-9 for _, v in out)
    assert [d for d, _ in out] == sorted(d for d, _ in out)


def test_yield_curve_flat_conclusion():
    fred = {
        "DGS10": _series(300, lambda i: 5.02),
        "DGS2": _series(300, lambda i: 4.85),
        "BAMLC0A0CM": [], "BAMLH0A0HYM2": [], "BAMLH0A3HYC": [],
    }
    p = rp.build_yield_curve(fred)
    assert p["status"] == "ok"
    assert abs(p["current_pct"] - 0.17) < 0.011
    assert p["state"] == "flat" and p["lamp"] == "warn"
    assert "偏平" in p["conclusion"]


def test_yield_curve_inverted_conclusion():
    fred = {
        "DGS10": _series(300, lambda i: 4.00),
        "DGS2": _series(300, lambda i: 4.60),
        "BAMLC0A0CM": [], "BAMLH0A0HYM2": [], "BAMLH0A3HYC": [],
    }
    p = rp.build_yield_curve(fred)
    assert p["state"] == "inverted" and p["lamp"] == "bad"
    assert "倒掛" in p["conclusion"]


# ------------------------------------------------------------------- spreads

def test_credit_spreads_bp_conversion():
    fred = {
        "DGS10": [], "DGS2": [],
        "BAMLC0A0CM": _series(300, lambda i: 0.96),
        "BAMLH0A0HYM2": _series(300, lambda i: 3.55),
        "BAMLH0A3HYC": _series(300, lambda i: 13.32),
    }
    p = rp.build_credit_spreads(fred)
    assert p["tiers"]["IG"]["bp"] == 96
    assert p["tiers"]["HY"]["bp"] == 355
    assert p["tiers"]["CCC"]["bp"] == 1332
    assert p["lamp"] == "good"


# ------------------------------------------------------------------ quadrant

def test_quadrant_classification():
    assert rp.quadrant(101, 101) == "leading"
    assert rp.quadrant(101, 99) == "weakening"
    assert rp.quadrant(99, 99) == "lagging"
    assert rp.quadrant(99, 101) == "improving"
    assert rp.quadrant(100, 100) == "leading"  # boundary sits in leading


def test_rrg_points_outperformer_is_leading_or_improving():
    dates = _dates(400)
    # sector outperformance accelerates: RS grows convexly
    rs = [(d, 100.0 + i * 0.02 + i * i * 0.0004) for i, d in enumerate(dates)]
    weekly = rp.block_closes(rs)
    pts = rp.rrg_points(weekly)
    assert len(pts) >= 26
    _, ratio, mom = pts[-1]
    assert ratio > 100 and mom > 100
    assert rp.quadrant(ratio, mom) == "leading"


def test_rrg_points_laggard_is_lagging_or_weakening():
    dates = _dates(400)
    rs = [(d, 200.0 - i * 0.02 - i * i * 0.0004) for i, d in enumerate(dates)]
    weekly = rp.block_closes(rs)
    pts = rp.rrg_points(weekly)
    _, ratio, mom = pts[-1]
    assert ratio < 100 and mom < 100
    assert rp.quadrant(ratio, mom) == "lagging"


# -------------------------------------------------------------- flow sentence

def test_flow_sentence_names_in_and_out():
    rows = [
        {"t": "XLK", "ratio": 102.0, "mom": 101.5},
        {"t": "XLC", "ratio": 101.0, "mom": 100.8},
        {"t": "XLP", "ratio": 98.0, "mom": 98.9},
        {"t": "XLV", "ratio": 97.5, "mom": 99.0},
        {"t": "XLE", "ratio": 100.2, "mom": 99.9},
    ]
    ins, outs, s = rp.flow_sentence(rows)
    assert "XLK" in ins and "XLC" in ins
    assert "XLP" in outs and "XLV" in outs
    assert "流出" in s and "流入" in s
    assert s.index("XLP") < s.index("XLK")  # outflow named before inflow


def test_flow_sentence_no_direction():
    rows = [{"t": "XLK", "ratio": 100.0, "mom": 100.0}]
    ins, outs, s = rp.flow_sentence(rows)
    assert ins == [] and outs == []
    assert "未見明顯方向" in s


def test_parse_fred_csv_observation_date_header():
    text = "observation_date,DGS2\n2026-12-01,4.84\n2026-12-02,.\n2026-12-03,4.86\n"
    rows = rp.parse_fred_csv(text, "DGS2")
    assert rows == [("2026-12-01", 4.84), ("2026-12-03", 4.86)]


# ------------------------------------------------------- breadth / momentum

def _closes_map():
    dates = _dates(600)
    closes = {}
    # SPY: steady uptrend
    closes["SPY"] = [(d, 100.0 * (1.0008 ** i)) for i, d in enumerate(dates)]
    closes["RSP"] = [(d, 100.0 * (1.0006 ** i)) for i, d in enumerate(dates)]
    for t, _ in rp.SECTORS:
        closes[t] = [(d, 50.0 * (1.0009 ** i)) for i, d in enumerate(dates)]
    for t, _ in rp.INDICES:
        if t not in closes:
            closes[t] = [(d, 80.0 * (1.0007 ** i)) for i, d in enumerate(dates)]
    return closes


def test_breadth_all_above_in_uptrend():
    p = rp.build_breadth(_closes_map())
    assert p["above50_pct"] == 100 and p["above200_pct"] == 100
    assert p["lamp"] == "good"
    assert len(p["sectors"]) == 11


def test_momentum_uptrend_values():
    p = rp.build_momentum(_closes_map())
    assert len(p["indices"]) == 4
    spy = [r for r in p["indices"] if r["t"] == "SPY"][0]
    assert spy["dist200"] > 0 and spy["ret6m"] > 0
    assert 50 <= spy["rsi"] <= 100


def test_rotation_builds_with_synthetic_data():
    p = rp.build_rotation(_closes_map())
    assert p["status"] == "ok"
    assert len(p["sectors"]) == 11
    for r in p["sectors"]:
        assert len(r["trail"]) == 26
        assert r["quadrant"] in rp.QUADRANT_ZH


# --------------------------------------------------------------- degradation

def test_build_all_degrades_when_sources_fail():
    empty_fred = {sid: [] for sid in rp.FRED_IDS}
    payload = rp.build_all(fred=empty_fred, closes={})
    for key in ("yield_curve", "credit_spreads", "breadth", "rotation", "momentum"):
        assert payload["panels"][key]["status"] == "pending", key
    assert "generated_for_ny" in payload


def test_panel_failure_isolated():
    fred = {
        "DGS10": _series(300, lambda i: 5.02),
        "DGS2": _series(300, lambda i: 4.85),
        "BAMLC0A0CM": _series(10, lambda i: 0.96),  # too short -> panel fails
        "BAMLH0A0HYM2": _series(10, lambda i: 3.55),
        "BAMLH0A3HYC": _series(10, lambda i: 13.32),
    }
    payload = rp.build_all(fred=fred, closes=_closes_map())
    assert payload["panels"]["yield_curve"]["status"] == "ok"
    assert payload["panels"]["credit_spreads"]["status"] == "pending"
    assert payload["panels"]["rotation"]["status"] == "ok"


# ------------------------------------------------------ last-good / guard

def _good_fred():
    return {
        "DGS10": _series(300, lambda i: 5.02),
        "DGS2": _series(300, lambda i: 4.85),
        "BAMLC0A0CM": _series(300, lambda i: 0.96),
        "BAMLH0A0HYM2": _series(300, lambda i: 3.55),
        "BAMLH0A3HYC": _series(300, lambda i: 13.32),
    }


def test_last_good_panel_survives_source_outage():
    good = rp.build_all(fred=_good_fred(), closes=_closes_map())
    assert good["panels"]["yield_curve"]["status"] == "ok"
    good_as_of = good["panels"]["yield_curve"]["as_of"]
    # Next run: FRED dead -> FRED panels fail, price panels still build.
    empty_fred = {sid: [] for sid in rp.FRED_IDS}
    payload = rp.build_all(fred=empty_fred, closes=_closes_map(), previous=good)
    yc = payload["panels"]["yield_curve"]
    assert yc["status"] == "ok"            # carried, not pending
    assert yc["as_of"] == good_as_of       # keeps its own (older) date
    assert yc["carried_over"] is True
    assert payload["panels"]["credit_spreads"]["carried_over"] is True
    assert payload["panels"]["breadth"]["status"] == "ok"
    assert "carried_over" not in payload["panels"]["breadth"]  # freshly built


def test_last_good_not_used_without_previous_ok():
    empty_fred = {sid: [] for sid in rp.FRED_IDS}
    payload = rp.build_all(fred=empty_fred, closes={}, previous=None)
    assert payload["panels"]["yield_curve"]["status"] == "pending"
    prev_pending = {"panels": {"yield_curve": {"status": "pending"}}}
    payload2 = rp.build_all(fred=empty_fred, closes={}, previous=prev_pending)
    assert payload2["panels"]["yield_curve"]["status"] == "pending"


def test_should_skip_requires_fresh_healthy_file():
    good = rp.build_all(fred=_good_fred(), closes=_closes_map())
    day = good["generated_for_ny"]
    assert rp.should_skip(good, day) is True
    assert rp.should_skip(good, "1999-01-01") is False   # different NY day
    assert rp.should_skip(None, day) is False
    hurt = rp.build_all(fred={sid: [] for sid in rp.FRED_IDS}, closes={},
                         previous=None)
    hurt["generated_for_ny"] = day
    assert rp.should_skip(hurt, day) is False            # pending panels
    carried = rp.build_all(fred={sid: [] for sid in rp.FRED_IDS},
                            closes=_closes_map(), previous=good)
    carried["generated_for_ny"] = day
    assert rp.all_panels_ok(carried) is True             # displayable…
    assert rp.should_skip(carried, day) is False         # …but not fresh


def test_fetch_fred_retries_with_backoff(monkeypatch=None):
    import urllib.request
    import risk_panels

    calls = {"n": 0}
    sleeps = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"observation_date,DGS2\n2026-12-01,4.84\n"

    def flaky(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("stall")
        return _Resp()

    orig_urlopen = urllib.request.urlopen
    orig_sleep = risk_panels.time.sleep
    urllib.request.urlopen = flaky
    risk_panels.time.sleep = sleeps.append
    try:
        rows = risk_panels.fetch_fred("DGS2")
    finally:
        urllib.request.urlopen = orig_urlopen
        risk_panels.time.sleep = orig_sleep
    assert rows == [("2026-12-01", 4.84)]
    assert calls["n"] == 3
    assert sleeps and all(s > 0 for s in sleeps)         # pauses happened
    assert sleeps == sorted(sleeps)                      # and they grow


class _FakeResp:
    def __init__(self, body):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _patched_urlopen(handler):
    """Swap urllib.request.urlopen + risk_panels sleep; return a restore fn."""
    import urllib.request
    import risk_panels

    orig_urlopen = urllib.request.urlopen
    orig_sleep = risk_panels.time.sleep
    urllib.request.urlopen = handler
    risk_panels.time.sleep = lambda s: None  # keep the test fast

    def restore():
        urllib.request.urlopen = orig_urlopen
        risk_panels.time.sleep = orig_sleep

    return restore


def test_fetch_fred_prefers_mirror():
    seen_urls = []

    def handler(req, timeout=None):
        seen_urls.append(req.full_url)
        return _FakeResp(b"observation_date,DGS10\n2026-12-23,5.03\n2026-12-24,5.04\n")

    restore = _patched_urlopen(handler)
    try:
        rows = rp.fetch_fred("DGS10")
    finally:
        restore()
    assert rows == [("2026-12-23", 5.03), ("2026-12-24", 5.04)]
    assert len(seen_urls) == 1
    assert "fred-cache" in seen_urls[0] and "DGS10" in seen_urls[0]
    assert "fred.stlouisfed.org" not in seen_urls[0]


def test_fetch_fred_falls_back_to_fredgraph():
    seen_urls = []

    def handler(req, timeout=None):
        seen_urls.append(req.full_url)
        if "fred-cache" in req.full_url:
            raise TimeoutError("mirror stall")
        return _FakeResp(b"observation_date,BAMLC0A0CM\n2026-12-24,0.96\n")

    restore = _patched_urlopen(handler)
    try:
        rows = rp.fetch_fred("BAMLC0A0CM")
    finally:
        restore()
    assert rows == [("2026-12-24", 0.96)]
    assert any("fred-cache" in u for u in seen_urls)          # mirror tried
    assert "fred.stlouisfed.org" in seen_urls[-1]             # then fredgraph


def test_parse_mirror_fixture_format():
    # The mirror files are fredgraph-format CSV (same header, "." blanks).
    text = ("observation_date,BAMLH0A3HYC\n2026-12-22,13.40\n"
            "2026-12-23,.\n2026-12-24,13.36\n")
    rows = rp.parse_fred_csv(text, "BAMLH0A3HYC")
    assert rows == [("2026-12-22", 13.40), ("2026-12-24", 13.36)]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("[OK]", fn.__name__)
    print(str(len(fns)) + " tests passed")
