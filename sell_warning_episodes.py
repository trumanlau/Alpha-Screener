#!/usr/bin/env python3
"""Episode-based publication layer for SELL Warning risk signals.

Why this module exists
----------------------
``scanner.detect_sell_warning()`` is a stateless detector: any watchlist
stock that satisfies the heavy-volume breakdown conditions produces a
card, and the dashboard re-publishes the top 6 on *every* scan.  A stock
sitting in a breakdown zone therefore "rings" scan after scan with no new
information — the archive for 2026-12-21/22 shows 139 of 144 scans
carrying a SELL Warning, with one ticker re-published 66 times in two
days.  A replay of the detector over 2024–2025 daily data (824 trigger
ticker-days) shows the trigger itself has almost no 14-day directional
discrimination versus an unconditional baseline, so re-printing the same
warning adds noise, not signal.

This layer changes *publication*, never *detection*:

* Detection is untouched — every candidate the detector emits is still
  recorded (lifecycle + the decision log below).  Recall is the KPI for
  a risk alarm; nothing is filtered out of the record.
* A candidate is published as a fresh dashboard card only when it carries
  new information:
    - ``NEW_EPISODE``    — first trigger of a new breakdown episode;
    - ``ESCALATION``     — the episode's tier rises to ACTION;
    - ``MATERIAL_DROP``  — price has fallen at least
      ``max(3%, 0.75 x ATR%)`` below the last *published* price.
  (A marginal new low inside the tripwire is *not* a republication
  reason: on a trigger day RVOL >= 1.35 holds by construction, so a
  "new low on volume" test would re-ring almost every repeat trigger.
  The ongoing entry still flags ``newLowToday`` so the information is
  visible without a fresh card.)
  Otherwise the candidate is folded into ``ongoing`` — still listed in
  the payload (``ongoing_sell_warnings``) with its day count and change
  since episode start, but it no longer occupies a fresh-card slot or
  re-rings as if it were news.
* Tier is a *display/priority* label only (single dimension: the day's
  move severity).  It never gates recording, and every tier is logged.
    - ``ACTION``  — change <= -15%, or move >= 4 ATR, or
      (change <= -8% and move >= 2.5 ATR);
    - ``WARNING`` — any other confirmed breakdown candidate.
  Extreme single-day crashes therefore publish immediately, exactly as
  before — no confirmation delay is introduced anywhere.
* ``dropClass`` is an *annotation*, never a gate: ``EVENT_SHOCK`` marks a
  price pattern consistent with an event-driven repricing (single-day
  move <= -10%, or a >= 5% gap down that underperforms the benchmark by
  >= 5pp).  It changes the wording on the card, never whether the card
  is published.
* Every decision — published or folded — is appended to a capped
  decision log in the state file with its reason, so any suppressed
  republication can be audited after the fact.

State shape (``data/sell_warning_episodes.json``)::

    {
      "version": 1,
      "episodes": {ticker: {episode fields}},
      "log": [{ts, ticker, decision, reason, price, tier}, ...]  # capped
    }

An episode expires when its ticker has not triggered for
``EPISODE_EXPIRY_DAYS`` calendar days; the next trigger then opens a new
episode and publishes as ``NEW_EPISODE`` again.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple

STATE_VERSION = 1
EPISODE_EXPIRY_DAYS = 10
MAX_LOG_ENTRIES = 500
MAX_PUBLISHED = 6

# Tier thresholds (single dimension: severity of today's move).
ACTION_CHANGE_PCT = -15.0
ACTION_MOVE_ATR = 4.0
ACTION_COMBO_CHANGE_PCT = -8.0
ACTION_COMBO_MOVE_ATR = 2.5

# Tripwire: re-publish when price falls this far below the last
# published price — the wider of a flat 3% or 0.75 x the stock's ATR%.
TRIPWIRE_FLAT_PCT = 3.0
TRIPWIRE_ATR_MULT = 0.75

# EVENT_SHOCK annotation thresholds (label only, never a gate).
EVENT_SHOCK_CHANGE_PCT = -10.0
EVENT_SHOCK_GAP_PCT = -5.0
EVENT_SHOCK_EXCESS_PCT = -5.0


def empty_state() -> Dict[str, Any]:
    return {"version": STATE_VERSION, "episodes": {}, "log": []}


def _normalise_state(state: Any) -> Dict[str, Any]:
    if not isinstance(state, dict):
        return empty_state()
    episodes = state.get("episodes")
    log = state.get("log")
    return {
        "version": STATE_VERSION,
        "episodes": episodes if isinstance(episodes, dict) else {},
        "log": log if isinstance(log, list) else [],
    }


def classify_tier(change_pct: float, move_atr: float) -> str:
    """Display tier from today's move severity (single dimension)."""
    if (
        change_pct <= ACTION_CHANGE_PCT
        or move_atr >= ACTION_MOVE_ATR
        or (change_pct <= ACTION_COMBO_CHANGE_PCT and move_atr >= ACTION_COMBO_MOVE_ATR)
    ):
        return "ACTION"
    return "WARNING"


def classify_drop(change_pct: float, gap_pct: float, excess_ret1: float) -> Optional[str]:
    """Price-pattern annotation.  Returns 'EVENT_SHOCK' or None."""
    if change_pct <= EVENT_SHOCK_CHANGE_PCT:
        return "EVENT_SHOCK"
    if gap_pct <= EVENT_SHOCK_GAP_PCT and excess_ret1 <= EVENT_SHOCK_EXCESS_PCT:
        return "EVENT_SHOCK"
    return None


def _tripwire_pct(atr_pct: float) -> float:
    return max(TRIPWIRE_FLAT_PCT, TRIPWIRE_ATR_MULT * atr_pct)


def decide_publications(
    candidates: List[Dict[str, Any]],
    state: Any,
    now: datetime,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Split detector candidates into fresh cards vs ongoing episodes.

    ``candidates`` are the dicts returned by ``detect_sell_warning()``
    (enriched in place for published ones).  Returns
    ``(published, ongoing_entries, ongoing_candidates, new_state)``.
    ``ongoing_entries`` are lightweight payload dicts;
    ``ongoing_candidates`` are the full candidate dicts behind them, so
    callers can still record them (e.g. in the lifecycle ledger).
    Every candidate is accounted for: it is either published, folded
    into ``ongoing``, or (when the publish cap binds) listed in
    ``ongoing`` with reason ``CAP``.
    """
    state = _normalise_state(state)
    episodes: Dict[str, Any] = state["episodes"]
    log: List[Dict[str, Any]] = state["log"]
    today = now.date()

    published: List[Dict[str, Any]] = []
    ongoing: List[Dict[str, Any]] = []
    ongoing_candidates: List[Dict[str, Any]] = []

    for cand in candidates:
        tk = str(cand.get("ticker", ""))
        if not tk:
            continue
        price = float(cand.get("price", 0.0) or 0.0)
        change_pct = float(cand.get("changePct", 0.0) or 0.0)
        atr_pct = float(cand.get("_atrPct", 0.0) or 0.0)
        move_atr = float(cand.get("_moveAtr", 0.0) or 0.0)
        gap_pct = float(cand.get("_gapPct", 0.0) or 0.0)
        excess_ret1 = float(cand.get("_excessRet1", 0.0) or 0.0)
        tier = classify_tier(change_pct, move_atr)
        drop_class = classify_drop(change_pct, gap_pct, excess_ret1)

        ep = episodes.get(tk)
        if ep is not None:
            try:
                last_trigger = datetime.fromisoformat(ep["last_trigger_at"]).date()
            except Exception:
                last_trigger = today
            if (today - last_trigger).days > EPISODE_EXPIRY_DAYS:
                ep = None  # stale episode: the next trigger is news again

        if ep is None:
            ep = {
                "ticker": tk,
                "region": cand.get("region", ""),
                "first_trigger_at": now.isoformat(),
                "last_trigger_at": now.isoformat(),
                "trigger_days": 0,
                "first_price": price,
                "episode_low": price,
                "last_published_price": None,
                "last_published_at": None,
                "published_count": 0,
                "tier": tier,
            }
            episodes[tk] = ep
            reason = "NEW_EPISODE"
            is_new_day = True
        else:
            last_date = datetime.fromisoformat(ep["last_trigger_at"]).date()
            is_new_day = today != last_date
            reason = ""

        if is_new_day:
            ep["trigger_days"] = int(ep.get("trigger_days", 0)) + 1
        ep["last_trigger_at"] = now.isoformat()
        new_low_today = price < float(ep.get("episode_low", price))
        if new_low_today:
            ep["episode_low"] = price

        if not reason:
            last_pub_price = ep.get("last_published_price")
            prev_tier = ep.get("tier", "WARNING")
            if tier == "ACTION" and prev_tier != "ACTION":
                reason = "ESCALATION"
            elif last_pub_price and price <= float(last_pub_price) * (
                1.0 - _tripwire_pct(atr_pct) / 100.0
            ):
                reason = "MATERIAL_DROP"
            else:
                reason = "NO_MATERIAL_CHANGE"
        ep["tier"] = tier

        change_since_first = (
            ((price / float(ep["first_price"])) - 1.0) * 100.0
            if ep.get("first_price")
            else 0.0
        )

        if reason == "NO_MATERIAL_CHANGE":
            entry = _ongoing_entry(
                cand, ep, price, tier, drop_class, change_since_first, reason
            )
            entry["newLowToday"] = bool(new_low_today)
            ongoing.append(entry)
            ongoing_candidates.append(cand)
        else:
            cand["riskTier"] = tier
            cand["publishReason"] = reason
            cand["episodeDay"] = int(ep.get("trigger_days", 1))
            cand["changeSinceEpisodeStartPct"] = round(change_since_first, 2)
            cand["newLowToday"] = bool(new_low_today)
            if drop_class:
                cand["dropClass"] = drop_class
                cand["dropClassNote"] = (
                    "Price pattern consistent with an event-driven repricing"
                )
                cand["dropClassNote_zh"] = "價格型態符合事件型急跌（重新定價）"
            ep["last_published_price"] = price
            ep["last_published_at"] = now.isoformat()
            ep["published_count"] = int(ep.get("published_count", 0)) + 1
            published.append(cand)

        log.append(
            {
                "ts": now.isoformat(),
                "ticker": tk,
                "decision": "PUBLISHED" if reason != "NO_MATERIAL_CHANGE" else "ONGOING",
                "reason": reason,
                "price": price,
                "tier": tier,
            }
        )

    # Publish cap: ACTION first, then the detector's own rank.  Anything
    # over the cap is not dropped — it is folded into ongoing with the
    # reason recorded, so the day's full picture stays auditable.
    published.sort(
        key=lambda c: (0 if c.get("riskTier") == "ACTION" else 1, -float(c.get("_sellRank", 0) or 0))
    )
    if len(published) > MAX_PUBLISHED:
        overflow = published[MAX_PUBLISHED:]
        published = published[:MAX_PUBLISHED]
        for cand in overflow:
            ep = episodes.get(str(cand.get("ticker", "")), {})
            ongoing_candidates.append(cand)
            ongoing.append(
                _ongoing_entry(
                    cand,
                    ep,
                    float(cand.get("price", 0.0) or 0.0),
                    cand.get("riskTier", "WARNING"),
                    cand.get("dropClass"),
                    float(cand.get("changeSinceEpisodeStartPct", 0.0) or 0.0),
                    "CAP",
                )
            )
            log.append(
                {
                    "ts": now.isoformat(),
                    "ticker": cand.get("ticker", ""),
                    "decision": "ONGOING",
                    "reason": "CAP",
                    "price": cand.get("price"),
                    "tier": cand.get("riskTier", "WARNING"),
                }
            )

    state["log"] = log[-MAX_LOG_ENTRIES:]
    return published, ongoing, ongoing_candidates, state


def _ongoing_entry(
    cand: Mapping[str, Any],
    ep: Mapping[str, Any],
    price: float,
    tier: str,
    drop_class: Optional[str],
    change_since_first: float,
    reason: str,
) -> Dict[str, Any]:
    entry = {
        "ticker": cand.get("ticker", ""),
        "name": cand.get("name", ""),
        "name_zh": cand.get("name_zh", ""),
        "region": cand.get("region", ""),
        "price": price,
        "changePct": cand.get("changePct"),
        "riskTier": tier,
        "episodeDay": int(ep.get("trigger_days", 1)) if ep else 1,
        "changeSinceEpisodeStartPct": round(change_since_first, 2),
        "firstTriggerAt": ep.get("first_trigger_at") if ep else None,
        "lastPublishedAt": ep.get("last_published_at") if ep else None,
        "publishedCount": int(ep.get("published_count", 0)) if ep else 0,
        "foldReason": reason,
    }
    if drop_class:
        entry["dropClass"] = drop_class
    return entry
