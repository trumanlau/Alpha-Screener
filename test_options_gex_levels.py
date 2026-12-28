#!/usr/bin/env python3
"""Unit tests for the GEX levels publishing in options_engine.py.

Covers: build_level_record field mapping, and write_gex_levels
publish/preserve behaviour. No network: compute_analytics output is
faked with a plain dict.
"""

import json

import options_engine as oe


def _fake_ana():
    return {
        "call_wall": 640.0,
        "put_wall": 580.0,
        "zero_gamma": 612.34,
        "spot_net_gex": 123456789.0,
        "gex_positive": True,
        "max_pain": 605.0,
        "iv_pct": 28.5,
        "pc_ratio": 0.83,
        "gex_profile": [{"k": 600.0, "call_gex": 1000.0, "put_gex": -500.0, "cum_gex": 500.0}],
    }


def test_build_level_record_maps_analytics_fields():
    rec = oe.build_level_record("META", "Meta Platforms", "Meta 臉書", False, 612.345, "2027-01-15", 21, _fake_ana())
    assert rec["ticker"] == "META"
    assert rec["name_en"] == "Meta Platforms"
    assert rec["is_etf"] is False
    assert rec["spot"] == 612.35  # rounded to 2dp
    assert rec["expiry"] == "2027-01-15"
    assert rec["dte"] == 21
    assert rec["call_wall"] == 640.0
    assert rec["put_wall"] == 580.0
    assert rec["zero_gamma"] == 612.34
    assert rec["net_gex"] == 123456789.0  # from spot_net_gex
    assert rec["gex_positive"] is True
    assert rec["max_pain"] == 605.0
    assert rec["iv_pct"] == 28.5
    assert rec["pc_ratio"] == 0.83
    assert len(rec["gex_profile"]) == 1


def test_build_level_record_tolerates_missing_analytics():
    rec = oe.build_level_record("XYZ", "X", "X", True, 10.0, None, 7, {})
    assert rec["call_wall"] is None
    assert rec["net_gex"] is None
    assert rec["gex_profile"] == []


def test_write_gex_levels_empty_sink_preserves_existing_file(tmp_path):
    path = tmp_path / "gex_levels.json"
    path.write_text('{"sentinel": true}', encoding="utf-8")
    assert oe.write_gex_levels({}, "2026-12-28 15:00 HKT", "2026-12-28", path=path) is False
    assert path.read_text(encoding="utf-8") == '{"sentinel": true}'


def test_write_gex_levels_empty_sink_creates_nothing(tmp_path):
    path = tmp_path / "gex_levels.json"
    assert oe.write_gex_levels({}, "2026-12-28 15:00 HKT", "2026-12-28", path=path) is False
    assert not path.exists()


def test_write_gex_levels_writes_sorted_payload(tmp_path):
    path = tmp_path / "gex_levels.json"
    sink = {
        "META": oe.build_level_record("META", "Meta", "Meta", False, 612.0, "2027-01-15", 21, _fake_ana()),
        "AAPL": oe.build_level_record("AAPL", "Apple", "蘋果", False, 270.0, "2027-01-15", 21, _fake_ana()),
    }
    assert oe.write_gex_levels(sink, "2026-12-28 15:00 HKT", "2026-12-28", path=path) is True
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["updated_at_hkt"] == "2026-12-28 15:00 HKT"
    assert payload["session_date_ny"] == "2026-12-28"
    assert payload["count"] == 2
    assert [lv["ticker"] for lv in payload["levels"]] == ["AAPL", "META"]
