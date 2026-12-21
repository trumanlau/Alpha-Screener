#!/usr/bin/env python3
"""Persistent signal lifecycle tracking for the Alpha Screener.

This module deliberately does not score or select stocks.  ``scanner.py``
remains the sole owner of strategy conditions, ML conviction and the entry,
stop and target levels.  The lifecycle layer only remembers a signal after
the scanner has emitted it, follows the observed price on later scans, and
records how it ended.

Why price-based holding?
------------------------
``analyze_ticker()`` returns ``None`` as soon as a strategy condition stops
being true (for example RSI(2) normalises), so there is no later conviction
score from which to infer "decay" without refactoring the strategy code.
Treating disappearance as an exit would therefore reproduce the original
bug.  Instead, an absent signal becomes ``FADING`` while its original stop,
targets and time limit continue to decide the outcome.

State shape (``data/signal_lifecycle.json``)::

    {
      "version": 1,
      "last_scan_at": "...",
      "open": [record, ...],
      "closed": [record, ...]
    }

The file is rewritten as one deterministic JSON document rather than appended
to.  Runs are already serialised by the workflow concurrency group and start
from fresh ``main``; the timestamp guard below additionally makes a repeated
or older queued run a no-op instead of letting it roll state backwards.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional

STATE_VERSION = 1
MAX_CLOSED_RECORDS = 300

# Calendar-day limits.  They are intentionally a little wider than the
# trading-day language in the scanner's exit rules so weekends and holidays
# do not shorten a setup.  These limits close the *record*; they do not alter
# which stocks the scanner selects or how it scores them.
MAX_HOLD_DAYS = {
    "Oversold Reversal": 14,
    "RS Pullback": 14,
    "HK Bear CBBC": 10,
    "BB Squeeze": 35,
    "20D Trend": 35,
    "SELL Warning": 14,
}
DEFAULT_MAX_HOLD_DAYS = 14

# A missing price is not evidence that a setup ended.  Only close for data
# dropout after this many scans of that signal's own region have failed to
# return a price for the ticker.
DATA_DROPOUT_SCANS = 12

OPEN_STATUSES = {"ACTIVE", "FADING", "T1_HIT"}


def empty_state() -> Dict[str, Any]:
    return {"version": STATE_VERSION, "last_scan_at": None, "open": [], "closed": []}


def _parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _normalise_state(state: Any) -> Dict[str, Any]:
    if not isinstance(state, dict):
        return empty_state()
    open_records = state.get("open")
    closed_records = state.get("closed")
    return {
        "version": STATE_VERSION,
        "last_scan_at": state.get("last_scan_at"),
        "open": [r for r in open_records if isinstance(r, dict)] if isinstance(open_records, list) else [],
        "closed": [r for r in closed_records if isinstance(r, dict)] if isinstance(closed_records, list) else [],
    }


def _is_short(record: Mapping[str, Any]) -> bool:
    return str(record.get("direction", "LONG")).upper() in {"BEAR", "SELL", "SHORT"}


def _return_pct(record: Mapping[str, Any], price: float) -> float:
    entry = float(record["entry_price"])
    raw = (price / entry - 1.0) * 100.0 if entry else 0.0
    return round(-raw if _is_short(record) else raw, 2)


def _r_multiple(record: Mapping[str, Any], price: float) -> Optional[float]:
    entry = float(record["entry_price"])
    stop = float(record["stop"])
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    gain = entry - price if _is_short(record) else price - entry
    return round(gain / risk, 2)


def _new_record(signal: Mapping[str, Any], now: datetime) -> Optional[Dict[str, Any]]:
    try:
        entry = float(signal["price"])
        stop = float(signal["stopLoss"])
        target1 = float(signal["target1"])
        target2 = float(signal["target2"])
    except (KeyError, TypeError, ValueError):
        return None
    if entry <= 0 or stop <= 0 or target1 <= 0 or target2 <= 0:
        return None

    ticker = str(signal["ticker"])
    strategy = str(signal["strategy"])
    entered_at = now.isoformat()
    return {
        "id": f"{ticker}|{strategy}|{entered_at}",
        "ticker": ticker,
        "name": signal.get("name"),
        "region": signal.get("region"),
        "currency": signal.get("currency"),
        "strategy": strategy,
        "direction": signal.get("direction", "LONG"),
        "status": "ACTIVE",
        "entered_at": entered_at,
        "entry_score": signal.get("conviction"),
        "entry_price": entry,
        "entry_zone": [signal.get("entryLow"), signal.get("entryHigh")],
        "stop": stop,
        "target1": target1,
        "target2": target2,
        "factors_at_entry": signal.get("factors", []),
        "ml_win_prob_at_entry": signal.get("mlWinProb"),
        "last_seen_at": entered_at,
        "last_score": signal.get("conviction"),
        "last_price": entry,
        "last_price_at": entered_at,
        "seen_count": 1,
        "absent_count": 0,
        "missing_price_count": 0,
        "max_favourable_pct": 0.0,
        "max_adverse_pct": 0.0,
        # For SELL warnings this is the deepest fall after the warning.
        "max_drawdown_pct": 0.0,
        "t1_hit_at": None,
        "closed_at": None,
        "exit_price": None,
        "exit_reason": None,
        "return_pct": None,
        "r_multiple": None,
    }


def _close(record: Dict[str, Any], reason: str, price: float, now: datetime) -> None:
    record["status"] = "CLOSED"
    record["closed_at"] = now.isoformat()
    record["exit_price"] = round(float(price), 4)
    record["exit_reason"] = reason
    record["return_pct"] = _return_pct(record, price)
    record["r_multiple"] = _r_multiple(record, price)


def _observe_price(record: Dict[str, Any], price: float, now: datetime) -> None:
    record["last_price"] = round(float(price), 4)
    record["last_price_at"] = now.isoformat()
    record["missing_price_count"] = 0
    ret = _return_pct(record, price)
    record["max_favourable_pct"] = round(max(float(record.get("max_favourable_pct", 0.0)), ret), 2)
    record["max_adverse_pct"] = round(min(float(record.get("max_adverse_pct", 0.0)), ret), 2)
    entry = float(record["entry_price"])
    raw = (price / entry - 1.0) * 100.0 if entry else 0.0
    record["max_drawdown_pct"] = round(min(float(record.get("max_drawdown_pct", 0.0)), raw), 2)


def _price_exit(record: Dict[str, Any], price: float, now: datetime) -> bool:
    """Apply stop/target rules.  Return True when the record closed."""
    short = _is_short(record)
    stop = float(record["stop"])
    target1 = float(record["target1"])
    target2 = float(record["target2"])
    is_sell_warning = record.get("strategy") == "SELL Warning"

    stop_hit = price >= stop if short else price <= stop
    t1_hit = price <= target1 if short else price >= target1
    t2_hit = price <= target2 if short else price >= target2

    # One scan gives one observed price, so stop and target cannot both be
    # crossed in a well-formed record.  Stop still wins defensively if the
    # scanner ever emits inconsistent levels.
    if stop_hit:
        _close(record, "CLEARED_REBOUND" if is_sell_warning else "STOP_HIT", price, now)
        return True
    if t2_hit:
        if not record.get("t1_hit_at"):
            record["t1_hit_at"] = now.isoformat()
        _close(record, "FOLLOWED_THROUGH" if is_sell_warning else "T2_HIT", price, now)
        return True
    if t1_hit and not record.get("t1_hit_at"):
        # The scanner's own rules generally trim/trail at T1 rather than
        # ending the whole setup, so record the milestone and keep following
        # the remainder to T2, stop or the time limit.
        record["t1_hit_at"] = now.isoformat()
        record["status"] = "T1_HIT"
    return False


def update_lifecycle(
    state: Any,
    signals: Iterable[Mapping[str, Any]],
    prices: Mapping[str, float],
    active_regions: Iterable[str],
    now: datetime,
) -> Dict[str, Any]:
    """Advance lifecycle state by one scan.

    ``signals`` should contain only signals freshly emitted for
    ``active_regions`` (not carried-forward cards).  ``prices`` should contain
    every ticker successfully fetched in those regions, including tickers
    whose signal disappeared; that second map is what makes an outcome
    observable after disappearance.
    """
    result = _normalise_state(state)
    previous_scan = _parse_time(result.get("last_scan_at"))
    if previous_scan is not None:
        try:
            if now <= previous_scan:
                return result
        except TypeError:
            # A timezone-naive legacy timestamp should not break production.
            pass

    regions = set(active_regions)
    fresh = [s for s in signals if s.get("region") in regions and s.get("ticker") and s.get("strategy")]
    fresh_by_key = {(str(s["ticker"]), str(s["strategy"])): s for s in fresh}

    still_open: List[Dict[str, Any]] = []
    newly_closed: List[Dict[str, Any]] = []
    handled_keys = set()

    for record in result["open"]:
        key = (str(record.get("ticker")), str(record.get("strategy")))
        # Another region was not scanned: leave its records exactly alone.
        if record.get("region") not in regions:
            still_open.append(record)
            continue
        handled_keys.add(key)

        signal = fresh_by_key.get(key)
        if signal is not None:
            record["last_seen_at"] = now.isoformat()
            record["last_score"] = signal.get("conviction")
            record["seen_count"] = int(record.get("seen_count", 0)) + 1
            record["absent_count"] = 0
            if record.get("status") != "T1_HIT":
                record["status"] = "ACTIVE"
        else:
            record["absent_count"] = int(record.get("absent_count", 0)) + 1
            if record.get("status") != "T1_HIT":
                record["status"] = "FADING"

        price = prices.get(str(record.get("ticker")))
        if price is None or float(price) <= 0:
            record["missing_price_count"] = int(record.get("missing_price_count", 0)) + 1
            if record["missing_price_count"] >= DATA_DROPOUT_SCANS:
                last_price = float(record.get("last_price") or record["entry_price"])
                _close(record, "DATA_DROPOUT_CONFIRMED", last_price, now)
                newly_closed.append(record)
            else:
                still_open.append(record)
            continue

        price = float(price)
        _observe_price(record, price, now)
        if _price_exit(record, price, now):
            newly_closed.append(record)
            continue

        entered_at = _parse_time(record.get("entered_at"))
        max_days = MAX_HOLD_DAYS.get(str(record.get("strategy")), DEFAULT_MAX_HOLD_DAYS)
        if entered_at is not None and now - entered_at >= timedelta(days=max_days):
            if record.get("strategy") == "SELL Warning":
                reason = "FOLLOWED_THROUGH" if record.get("t1_hit_at") else "EXPIRED"
            else:
                reason = "EXPIRED_AFTER_T1" if record.get("t1_hit_at") else "EXPIRED"
            _close(record, reason, price, now)
            newly_closed.append(record)
        else:
            still_open.append(record)

    # Open genuinely new signals.  A signal that closed on this same scan is
    # not reopened until a later scan emits it again, which prevents a stop
    # hit and an immediate duplicate entry at the same timestamp.
    for key, signal in fresh_by_key.items():
        if key in handled_keys:
            continue
        record = _new_record(signal, now)
        if record is not None:
            still_open.append(record)

    closed = result["closed"] + newly_closed
    closed.sort(key=lambda r: str(r.get("closed_at") or ""))
    still_open.sort(key=lambda r: (str(r.get("region") or ""), str(r.get("ticker") or ""), str(r.get("strategy") or "")))
    return {
        "version": STATE_VERSION,
        "last_scan_at": now.isoformat(),
        "open": still_open,
        "closed": closed[-MAX_CLOSED_RECORDS:],
    }


def lifecycle_payload(state: Mapping[str, Any], recently_closed: int = 20) -> Dict[str, Any]:
    """Small dashboard-facing view; additive, so old dashboards ignore it."""
    closed = list(state.get("closed", []))
    return {
        "version": state.get("version", STATE_VERSION),
        "last_scan_at": state.get("last_scan_at"),
        "open": list(state.get("open", [])),
        "recently_closed": closed[-recently_closed:][::-1],
    }
