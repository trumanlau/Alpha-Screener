#!/usr/bin/env python3
"""Options-flow second evidence for technical signals.

The technical scanner says which chart looks good. This module answers a
separate question: had unusually large options positioning already appeared
in that name after a recent US close, and did it lean the same way? It is
deliberately not a signal source. Nothing here changes strategy conditions,
ML scoring, the 6.8 entry line, sorting, or alerts; the module only attaches
CONFIRMS, CONTRADICTS, or NO_OPINION to signals the scanner already produced.

The daily Whale Flow job publishes ``data/whale_flow.json`` after each US
close from its frozen primary-signal ledger (7.0+ contract clusters,
risk-reversal/collar shapes of at least US$1m, and large index flow). GitHub
Actions does not rescrape Nasdaq: duplicating a 521-symbol browser extraction
inside a 15-minute scan would be slow, fragile, and impossible to verify the
same way. A committed summary is versioned, and if the daily job fails the
file simply ages until this reader stops using it.

Honesty rules, in order:

* Intraday technical signals are matched with flow from a completed US
  session, never described as live flow. Every verdict carries the session
  date and its age in US business days.
* Flow speaks for at most three US business days, and not after every leg
  has expired. Older flow becomes NO_OPINION rather than hanging around.
* Same-session direction is provisional until next-session open interest
  checks it. OI-confirmed flow is strong, partial is moderate, provisional
  is weak, and OI-reversed flow does not speak at all.
* Only two-read verified, directional records count. If the most recent
  usable session for a symbol contains both directions, the answer is
  NO_OPINION with a conflict reason; cherry-picking the agreeable side would
  manufacture confirmation.
* Hong Kong names and US names outside the whale universe get NO_OPINION with
  a coverage reason. The dashboard shows no badge for NO_OPINION, so an
  uncovered signal does not look inferior to a covered one.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

SCHEMA_VERSION = 1
MAX_FLOW_AGE_BUSINESS_DAYS = 3
US_EAST = ZoneInfo("America/New_York")

DIRECTION_SIGNS = {"LONG": 1, "BEAR": -1, "SELL": -1}
STRENGTH_BY_OI = {"oi_confirmed": "strong", "oi_partial": "moderate", "provisional": "weak"}
OI_RANK = {"provisional": 1, "oi_partial": 2, "oi_confirmed": 3}
OI_LABELS_ZH = {
    "oi_confirmed": "次日 OI 已確認新倉",
    "oi_partial": "次日 OI 部分確認",
    "provisional": "暫定，未經次日 OI 確認",
}
STATE_LABELS_ZH = {
    "CONFIRMS": "流量同方向",
    "CONTRADICTS": "流量反方向",
    "NO_OPINION": "流量冇意見",
}


def normalize_symbol(symbol: Any) -> str:
    """Whale uses BRK.B while the screener watchlist uses BRK-B."""
    return str(symbol or "").strip().upper().replace(".", "-")


def business_days_after(start: date, end: date) -> int:
    """Weekdays after ``start`` through ``end``; Friday to Monday is one.

    Holidays are not modelled. That can only make flow look a day older over
    a holiday, which is the safe direction for an evidence expiry rule.
    """
    if end <= start:
        return 0
    days = 0
    cursor = start + timedelta(days=1)
    while cursor <= end:
        if cursor.weekday() < 5:
            days += 1
        cursor += timedelta(days=1)
    return days


def _parse_date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _no_opinion(reason: str, detail_zh: str, **extra: Any) -> Dict[str, Any]:
    return {
        "state": "NO_OPINION",
        "label_zh": STATE_LABELS_ZH["NO_OPINION"],
        "reason": reason,
        "detail_zh": detail_zh,
        **extra,
    }


class WhaleFlowEvidence:
    """A loaded flow summary that can judge signals without raising."""

    def __init__(self, payload: Optional[Dict[str, Any]], status: str):
        self.status = status
        self.payload = payload if isinstance(payload, dict) else {}
        records = self.payload.get("records", [])
        self.records: List[Dict[str, Any]] = [r for r in records if isinstance(r, dict)] \
            if isinstance(records, list) else []
        covered = self.payload.get("covered_symbols", [])
        self.covered = {normalize_symbol(s) for s in covered} if isinstance(covered, list) else set()
        self.by_symbol: Dict[str, List[Dict[str, Any]]] = {}
        for record in self.records:
            self.by_symbol.setdefault(normalize_symbol(record.get("symbol")), []).append(record)

    @classmethod
    def load(cls, path: Path) -> "WhaleFlowEvidence":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls(None, "missing")
        except Exception:
            return cls(None, "corrupt")
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
            return cls(None, "unsupported_schema")
        return cls(payload, "ok")

    def meta(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "latest_session": self.payload.get("latest_session"),
            "generated_at": self.payload.get("generated_at"),
            "records": len(self.records),
            "max_age_business_days": MAX_FLOW_AGE_BUSINESS_DAYS,
            "source": self.payload.get("source"),
        }

    def _usable(self, symbol: str, us_today: date) -> tuple[List[Dict[str, Any]], Optional[str]]:
        """Records that may speak, plus why the rest may not."""
        usable: List[Dict[str, Any]] = []
        reasons: List[str] = []
        for record in self.by_symbol.get(symbol, []):
            session = _parse_date(record.get("session_date"))
            if session is None or record.get("predicted_sign") not in (-1, 1):
                reasons.append("direction_unclear")
                continue
            if record.get("verified_two_reads") is not True:
                reasons.append("single_read_unverified")
                continue
            if record.get("oi_status") == "oi_reversed":
                reasons.append("oi_reversed")
                continue
            age = business_days_after(session, us_today)
            if age > MAX_FLOW_AGE_BUSINESS_DAYS:
                reasons.append("flow_too_old")
                continue
            expiries = [d for d in (_parse_date(e) for e in record.get("expiries", [])) if d]
            if expiries and max(expiries) < us_today:
                reasons.append("contracts_expired")
                continue
            usable.append({**record, "_age": age, "_session": session})
        # Prefer the most informative explanation when several records fail.
        for preferred in ("oi_reversed", "contracts_expired", "flow_too_old",
                          "single_read_unverified", "direction_unclear"):
            if preferred in reasons:
                return usable, preferred
        return usable, None

    def judge(self, signal: Dict[str, Any], now: datetime) -> Dict[str, Any]:
        if signal.get("region") != "US":
            return _no_opinion("not_covered_hk", "港股未有期權流量覆蓋，唔代表訊號較弱。")
        if self.status != "ok":
            return _no_opinion("flow_unavailable", f"期權流量檔{self.status}，今次 scan 照常，流量唔表態。")

        symbol = normalize_symbol(signal.get("ticker"))
        if self.covered and symbol not in self.covered:
            return _no_opinion("not_covered_us", "呢隻美股唔喺 whale flow 掃描名單入面。")

        technical_sign = DIRECTION_SIGNS.get(str(signal.get("direction", "")).upper(), 0)
        if not technical_sign:
            return _no_opinion("technical_direction_unknown", "技術訊號方向未明，流量無從對照。")

        us_today = now.astimezone(US_EAST).date()
        usable, failure_reason = self._usable(symbol, us_today)
        if not usable:
            details = {
                "oi_reversed": "近期流量俾次日 OI 推翻咗，唔可以再當證據。",
                "contracts_expired": "近期流量嘅合約已經全部到期。",
                "flow_too_old": f"流量已經超過 {MAX_FLOW_AGE_BUSINESS_DAYS} 個美股工作日，過期唔再用。",
                "single_read_unverified": "近期流量未經兩次讀數核實，唔當證據。",
                "direction_unclear": "近期有大成交，但方向分唔清。",
            }
            reason = failure_reason or "no_recent_flow"
            return _no_opinion(reason, details.get(reason, "近期冇達到門檻嘅期權流量。"))

        # The newest session with usable flow supersedes older positioning.
        latest_session = max(r["_session"] for r in usable)
        current = [r for r in usable if r["_session"] == latest_session]
        signs = {r["predicted_sign"] for r in current}
        session_text = latest_session.isoformat()
        age = current[0]["_age"]
        if len(signs) > 1:
            return _no_opinion(
                "flow_conflicted",
                f"{session_text} 美股收市流量同時有睇升同睇跌嘅大倉，唔揀邊企。",
                session_date=session_text,
                age_business_days=age,
                records=[_public_record(r) for r in current],
            )

        flow_sign = signs.pop()
        state = "CONFIRMS" if flow_sign == technical_sign else "CONTRADICTS"
        # A session is only as credible as its weakest speaking record.
        oi_status = min((r.get("oi_status", "provisional") for r in current),
                        key=lambda s: OI_RANK.get(s, 1))
        if oi_status not in STRENGTH_BY_OI:
            oi_status = "provisional"
        premium = sum(r.get("premium_est") or 0 for r in current)
        headlines = "；".join(dict.fromkeys(_record_headline(r) for r in current))
        age_text = "今個美股時段收市後" if age == 0 else f"{age} 個美股工作日前"
        return {
            "state": state,
            "label_zh": STATE_LABELS_ZH[state],
            "reason": "same_direction" if state == "CONFIRMS" else "opposite_direction",
            "strength": STRENGTH_BY_OI[oi_status],
            "oi_status": oi_status,
            "session_date": session_text,
            "age_business_days": age,
            "flow_sign": flow_sign,
            "premium_est": premium,
            "detail_zh": (
                f"{session_text} 美股收市流量（{age_text}，{OI_LABELS_ZH[oi_status]}）："
                f"{headlines}，估計 premium US${premium / 1e6:.2f}M。呢個唔係即時流量。"
            ),
            "records": [_public_record(r) for r in current],
        }

    def attach(self, signals: Iterable[Dict[str, Any]], now: datetime) -> Dict[str, Any]:
        counts = {"CONFIRMS": 0, "CONTRADICTS": 0, "NO_OPINION": 0}
        for signal in signals:
            try:
                verdict = self.judge(signal, now)
            except Exception as exc:  # evidence must never take the scan down
                verdict = _no_opinion("flow_error", f"流量證據處理出錯，今次唔表態：{exc}")
            signal["whale_flow"] = verdict
            counts[verdict["state"]] = counts.get(verdict["state"], 0) + 1
        return {**self.meta(), "verdicts": counts}


def _record_headline(record: Dict[str, Any]) -> str:
    """Describe this record, not the symbol-level view.

    The real Dec-18 MU case shows why: the symbol view said 買 call 睇升, but
    after those calls expired the only speaking record was written calls.
    Borrowing the view headline would have labelled bearish flow bullish.
    """
    read = str(record.get("direction_read") or "")
    lowered = read.lower()
    if "written calls" in lowered:
        return "寫 call，唔預佢大升"
    if "written puts" in lowered:
        return "寫 put，肯接貨"
    if "bullish risk-reversal" in lowered:
        return "risk reversal，睇升"
    if "collar" in lowered:
        return "collar 對沖，驚跌"
    if "bearish/hedge" in lowered:
        return "買 put 對沖"
    if lowered.startswith("bullish"):
        return "買 call 睇升"
    if lowered.startswith("bearish"):
        return "睇跌倉"
    return read or str(record.get("signal_type") or "大額流量")


def _public_record(record: Dict[str, Any]) -> Dict[str, Any]:
    fields = ("signal_id", "session_date", "signal_type", "predicted_sign", "score",
              "premium_est", "contracts", "expiries", "strikes", "spot_at_signal",
              "direction_read", "direction_confidence", "direction_basis",
              "verified_two_reads", "view_headline", "oi_status", "oi_check_session", "legs")
    return {field: record.get(field) for field in fields}
