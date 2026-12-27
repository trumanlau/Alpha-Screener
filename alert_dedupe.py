"""Fingerprint-based de-duplication for outbound alert emails.

Replaces the old time-based cooldowns (buy alerts re-sent every 120 min,
market warnings every 24 h, exit alerts every 60 min) with state that
remembers the fingerprint of what was *actually emailed last*:

- Buy alerts: fingerprint = ticker + strategy + conviction + price.
  Re-email only when the signal is new, its strategy changed, conviction
  moved >= 1.0, or price moved >= 5% — all measured against the last
  emailed fingerprint, never against the last seen one, so slow drift
  accumulates until it crosses a real-change threshold. A ticker that
  drops out of the >= min_conviction list is pruned from state, so a
  later return counts as a brand-new alert.
- Market warnings: fingerprint = region + level + score. Re-email only
  when the level changes or the score moves >= 10 points. Returning to
  GREEN prunes the entry, so a later AMBER counts as new.
- Exit alerts: episode-based. A ``ticker:action`` key is emailed only
  the first time it triggers; it resets once the condition disappears,
  and an action-string change is a new key, hence a new alert.

State lives in ``data/email_alert_state.json`` and is shared by
``scanner.py`` (buy + market sections) and ``exit_monitor.py`` (exit
section); the scan workflow runs them sequentially, so there is no
write race. All planner functions are pure: they take the current state
and return ``(items_to_send, new_section_state)`` without mutating the
input. Callers commit the new section state only when the send succeeds
(or when there was nothing to send, so pruning/resets still persist);
a failed send leaves the old state in place and the alert is retried
on the next run.

OPS / SCAN-CRASH ticket emails (health_monitor.py) are deliberately not
covered here — they keep their own GitHub-issue-based de-duplication.
"""

from typing import Any, Dict, List, Tuple

STATE_VERSION = 1

CONVICTION_DELTA = 1.0
PRICE_MOVE_PCT = 5.0
MACRO_SCORE_DELTA = 10


def empty_state() -> Dict[str, Any]:
    return {"version": STATE_VERSION, "buy": {}, "macro": {}, "exit": []}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def buy_fingerprint(signal: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "strategy": str(signal.get("strategy", "")),
        "conviction": _as_float(signal.get("conviction")),
        "price": _as_float(signal.get("price")),
        "region": str(signal.get("region", "")),
    }


def _buy_changed(old: Dict[str, Any], new: Dict[str, Any]) -> bool:
    if old.get("strategy") != new.get("strategy"):
        return True
    if abs(new.get("conviction", 0.0) - old.get("conviction", 0.0)) >= CONVICTION_DELTA:
        return True
    old_price = old.get("price", 0.0)
    new_price = new.get("price", 0.0)
    if old_price > 0 and new_price > 0:
        if abs(new_price - old_price) / old_price * 100.0 >= PRICE_MOVE_PCT:
            return True
    elif new_price != old_price:
        return True
    return False


def plan_buy_alerts(
    state: Dict[str, Any],
    signals: List[Dict[str, Any]],
    min_conviction: float,
    active_regions: List[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Decide which buy signals to email and the next ``buy`` section.

    Only tickers in ``active_regions`` are pruned; entries belonging to
    markets not scanned this run are carried over untouched.
    """
    old_buy: Dict[str, Any] = state.get("buy", {}) if isinstance(state, dict) else {}
    candidates: Dict[str, Dict[str, Any]] = {}
    for s in signals:
        if _as_float(s.get("conviction")) < min_conviction:
            continue
        ticker = str(s.get("ticker", "")).strip()
        if ticker:
            candidates[ticker] = s

    new_buy: Dict[str, Any] = {}
    # Carry over entries for markets not scanned this run.
    for ticker, fp in old_buy.items():
        if isinstance(fp, dict) and fp.get("region") not in active_regions:
            new_buy[ticker] = fp

    to_send: List[Dict[str, Any]] = []
    for ticker, s in candidates.items():
        fp = buy_fingerprint(s)
        old_fp = old_buy.get(ticker)
        if not isinstance(old_fp, dict) or _buy_changed(old_fp, fp):
            to_send.append(s)
            new_buy[ticker] = fp
        else:
            # Unchanged: keep the last *emailed* fingerprint so drift is
            # always measured against what the user actually received.
            new_buy[ticker] = old_fp
    return to_send, new_buy


def plan_macro_warnings(
    state: Dict[str, Any],
    market_risk: Dict[str, Any],
    active_regions: List[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Decide which market warnings to email and the next ``macro`` section.

    ``market_risk`` maps region -> risk dict with ``level`` and ``score``.
    Returned warnings are ``{"region": region, **risk}`` dicts, matching
    what ``send_market_warning_email`` consumes.
    """
    old_macro: Dict[str, Any] = state.get("macro", {}) if isinstance(state, dict) else {}
    new_macro: Dict[str, Any] = dict(old_macro)
    to_send: List[Dict[str, Any]] = []
    for region in active_regions:
        risk = market_risk.get(region) or {}
        level = str(risk.get("level", ""))
        score = _as_float(risk.get("score"))
        if level not in ("AMBER", "RED"):
            # Back to GREEN (or unknown): prune so a later AMBER is new.
            new_macro.pop(region, None)
            continue
        old = old_macro.get(region)
        changed = (
            not isinstance(old, dict)
            or old.get("level") != level
            or abs(score - _as_float(old.get("score"))) >= MACRO_SCORE_DELTA
        )
        if changed:
            to_send.append({"region": region, **risk})
            new_macro[region] = {"level": level, "score": score}
    return to_send, new_macro


def plan_exit_alerts(
    state: Dict[str, Any],
    current_keys: List[str],
) -> Tuple[List[str], List[str]]:
    """Episode filter for exit alerts.

    ``current_keys`` are the ``ticker:action`` keys triggering right now.
    Returns ``(keys_to_send, new_exit_state)`` where the new state is
    exactly the current key set: a key already in state stays silent, a
    key that vanished resets, and a re-triggered key sends again.
    """
    old_keys = state.get("exit", []) if isinstance(state, dict) else []
    old_set = set(old_keys) if isinstance(old_keys, list) else set()
    current_set = set(current_keys)
    to_send = [k for k in current_keys if k not in old_set]
    return to_send, sorted(current_set)


def seed_state(signals_payload: Dict[str, Any], min_conviction: float) -> Dict[str, Any]:
    """Build initial state from the current ``data/signals.json`` payload.

    Used once, when the state file does not exist yet, so the first run
    after deployment does not re-email the whole standing alert list.
    """
    state = empty_state()
    if not isinstance(signals_payload, dict):
        return state
    for s in signals_payload.get("signals", []) or []:
        if _as_float(s.get("conviction")) < min_conviction:
            continue
        ticker = str(s.get("ticker", "")).strip()
        if ticker:
            state["buy"][ticker] = buy_fingerprint(s)
    for region, risk in (signals_payload.get("market_risk") or {}).items():
        if isinstance(risk, dict) and str(risk.get("level", "")) in ("AMBER", "RED"):
            state["macro"][region] = {
                "level": str(risk.get("level")),
                "score": _as_float(risk.get("score")),
            }
    return state
