#!/usr/bin/env python3
"""Tests for whale_flow.py, built from the real 2026-12-18 whale export.

TSLA's fresh puts, COIN's risk reversal, MU's two opposite 7.1 clusters,
MSTR's directionless shape, BE's single-read shape, and BRK.B's calls all
came from that session's ledger. Only OI statuses and technical directions
are varied, because no next-session OI check had run when this was written.
"""
import copy
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from whale_flow import WhaleFlowEvidence, business_days_after
from datetime import date

HKT = ZoneInfo("Asia/Hong_Kong")
# Monday 2026-12-21 during the US session: Dec-18 flow is one business day old.
MONDAY_US = datetime(2026, 12, 21, 23, 0, tzinfo=HKT)

REAL_RECORDS = [
    {"signal_id": "9a3e4a055edb066275cf", "session_date": "2026-12-18", "symbol": "TSLA",
     "signal_type": "high_score_single", "predicted_sign": -1, "score": 8.5,
     "premium_est": 6008087, "contracts": 34978, "expiries": ["2026-12-21"],
     "strikes": [385.0, 387.5, 390.0], "spot_at_signal": 391.85,
     "direction_read": "bearish/hedge-lean", "direction_confidence": "medium",
     "direction_basis": "contract_lean_plus_view_fallback", "verified_two_reads": True,
     "view_headline": "買 put 對沖", "oi_status": "provisional", "oi_check_session": None,
     "legs": [{"expiry": "2026-12-21", "strike": 390.0, "type": "P", "volume": 12728,
               "open_interest": 47, "premium_est": 3010172, "score": 8.5,
               "direction_read": "bearish/hedge-lean"}]},
    {"signal_id": "1736719517160d6b8d57", "session_date": "2026-12-18", "symbol": "COIN",
     "signal_type": "risk_reversal", "predicted_sign": 1, "score": 1.5,
     "premium_est": 1553436, "contracts": 7357, "expiries": ["2026-12-24"],
     "strikes": [90.0, 95.0], "spot_at_signal": 93.6,
     "direction_read": "bullish risk-reversal read (buy calls + write puts), provisional",
     "direction_confidence": "low", "direction_basis": None, "verified_two_reads": True,
     "view_headline": "risk reversal，睇升", "oi_status": "provisional",
     "oi_check_session": None, "legs": []},
    {"signal_id": "caa6a87e6d3c69a69cdc", "session_date": "2026-12-18", "symbol": "MU",
     "signal_type": "high_score_single", "predicted_sign": 1, "score": 7.1,
     "premium_est": 16399050, "expiries": ["2026-12-21"], "verified_two_reads": True,
     "direction_read": "bullish-lean", "oi_status": "provisional", "legs": []},
    {"signal_id": "158181677deac5125465", "session_date": "2026-12-18", "symbol": "MU",
     "signal_type": "high_score_single", "predicted_sign": -1, "score": 7.1,
     "premium_est": 5235488, "expiries": ["2026-12-23"], "verified_two_reads": True,
     "direction_read": "bearish-lean (written calls)", "oi_status": "provisional", "legs": []},
    {"signal_id": "ab0d7f3a1efbf8c32e65", "session_date": "2026-12-18", "symbol": "MSTR",
     "signal_type": "rr_collar_unclear", "predicted_sign": 0, "score": 4.1,
     "premium_est": 5823916, "expiries": ["2026-12-24"], "verified_two_reads": True,
     "oi_status": "provisional", "legs": []},
    {"signal_id": "168d13fc91bddc8cc5f1", "session_date": "2026-12-18", "symbol": "BE",
     "signal_type": "risk_reversal", "predicted_sign": 1, "score": 1.9,
     "premium_est": 1666133, "expiries": ["2026-12-24"], "verified_two_reads": False,
     "oi_status": "provisional", "legs": []},
    {"signal_id": "72e752d35f17f793b7c9", "session_date": "2026-12-18", "symbol": "BRK.B",
     "signal_type": "high_score_single", "predicted_sign": 1, "score": 7.1,
     "premium_est": 1157403, "expiries": ["2026-12-31"], "verified_two_reads": True,
     "view_headline": "買 call 睇升", "oi_status": "provisional", "legs": []},
]


def evidence(records=None):
    return WhaleFlowEvidence({
        "schema_version": 1, "latest_session": "2026-12-18",
        "covered_symbols": ["TSLA", "COIN", "MU", "MSTR", "BE", "BRK.B", "NVDA"],
        "records": copy.deepcopy(REAL_RECORDS if records is None else records),
    }, "ok")


def signal(ticker="COIN", direction="LONG", region="US"):
    return {"ticker": ticker, "direction": direction, "region": region,
            "strategy": "RS Pullback", "conviction": 7.2}


class WhaleFlowTests(unittest.TestCase):
    def test_three_states_from_real_flow(self):
        ev = evidence()
        confirms = ev.judge(signal("COIN", "LONG"), MONDAY_US)
        contradicts = ev.judge(signal("TSLA", "LONG"), MONDAY_US)
        sell_agrees = ev.judge(signal("TSLA", "SELL"), MONDAY_US)
        quiet = ev.judge(signal("NVDA", "LONG"), MONDAY_US)
        self.assertEqual(confirms["state"], "CONFIRMS")
        self.assertEqual(contradicts["state"], "CONTRADICTS")
        self.assertEqual(sell_agrees["state"], "CONFIRMS")
        self.assertEqual((quiet["state"], quiet["reason"]), ("NO_OPINION", "no_recent_flow"))
        self.assertEqual(confirms["session_date"], "2026-12-18")
        self.assertEqual(confirms["age_business_days"], 1)
        self.assertIn("唔係即時流量", confirms["detail_zh"])

    def test_conflicted_unclear_and_single_read_flow_stay_silent(self):
        ev = evidence()
        self.assertEqual(ev.judge(signal("MU"), MONDAY_US)["reason"], "flow_conflicted")
        self.assertEqual(ev.judge(signal("MSTR"), MONDAY_US)["reason"], "direction_unclear")
        self.assertEqual(ev.judge(signal("BE"), MONDAY_US)["reason"], "single_read_unverified")

    def test_oi_status_sets_strength_and_reversal_silences(self):
        for status, strength in (("provisional", "weak"), ("oi_partial", "moderate"),
                                 ("oi_confirmed", "strong")):
            records = copy.deepcopy(REAL_RECORDS)
            records[1]["oi_status"] = status
            verdict = evidence(records).judge(signal("COIN"), MONDAY_US)
            self.assertEqual((verdict["state"], verdict["strength"]), ("CONFIRMS", strength))
        records = copy.deepcopy(REAL_RECORDS)
        records[1]["oi_status"] = "oi_reversed"
        verdict = evidence(records).judge(signal("COIN"), MONDAY_US)
        self.assertEqual((verdict["state"], verdict["reason"]), ("NO_OPINION", "oi_reversed"))

    def test_expiry_and_age_end_the_evidence(self):
        ev = evidence()
        tuesday = datetime(2026, 12, 22, 23, 0, tzinfo=HKT)  # TSLA legs expired Dec-21
        self.assertEqual(ev.judge(signal("TSLA"), tuesday)["reason"], "contracts_expired")
        # COIN expires Dec-24; Dec-23 US is three business days after Dec-18 and
        # still speaks, Dec-24 would be four and must not.
        wednesday = datetime(2026, 12, 23, 23, 0, tzinfo=HKT)
        thursday = datetime(2026, 12, 24, 23, 0, tzinfo=HKT)
        self.assertEqual(ev.judge(signal("COIN"), wednesday)["state"], "CONFIRMS")
        self.assertEqual(ev.judge(signal("COIN"), thursday)["reason"], "flow_too_old")
        self.assertEqual(business_days_after(date(2026, 12, 18), date(2026, 12, 21)), 1)

    def test_expired_side_does_not_lend_its_headline(self):
        # Real MU: bullish Dec-21 calls expired, written Dec-23 calls remain.
        verdict = evidence().judge(signal("MU", "LONG"),
                                   datetime(2026, 12, 22, 23, 0, tzinfo=HKT))
        self.assertEqual(verdict["state"], "CONTRADICTS")
        self.assertIn("寫 call", verdict["detail_zh"])
        self.assertNotIn("買 call 睇升", verdict["detail_zh"])

    def test_coverage_and_symbol_normalization(self):
        ev = evidence()
        self.assertEqual(ev.judge(signal("0700.HK", region="HK"), MONDAY_US)["reason"],
                         "not_covered_hk")
        self.assertEqual(ev.judge(signal("NVO"), MONDAY_US)["reason"], "not_covered_us")
        self.assertEqual(ev.judge(signal("BRK-B"), MONDAY_US)["state"], "CONFIRMS")

    def test_newer_session_supersedes_older_positioning(self):
        records = copy.deepcopy(REAL_RECORDS)
        newer = copy.deepcopy(records[1])
        newer.update(signal_id="newer", session_date="2026-12-21", predicted_sign=-1,
                     view_headline="買 put 對沖", expiries=["2026-12-31"])
        records.append(newer)
        verdict = evidence(records).judge(signal("COIN", "LONG"),
                                          datetime(2026, 12, 22, 23, 0, tzinfo=HKT))
        self.assertEqual((verdict["state"], verdict["session_date"]),
                         ("CONTRADICTS", "2026-12-21"))

    def test_missing_and_corrupt_files_never_break_attach(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "whale_flow.json"
            corrupt = Path(tmp) / "corrupt.json"
            corrupt.write_text("{not json", encoding="utf-8")
            wrong_schema = Path(tmp) / "wrong.json"
            wrong_schema.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
            for path, status in ((missing, "missing"), (corrupt, "corrupt"),
                                 (wrong_schema, "unsupported_schema")):
                signals = [signal("COIN"), signal("0700.HK", region="HK")]
                meta = WhaleFlowEvidence.load(path).attach(signals, MONDAY_US)
                self.assertEqual(meta["status"], status)
                self.assertEqual(meta["verdicts"]["NO_OPINION"], 2)
                self.assertEqual(signals[0]["conviction"], 7.2)  # scoring untouched


if __name__ == "__main__":
    unittest.main()
