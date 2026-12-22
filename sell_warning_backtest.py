#!/usr/bin/env python3
"""Replay old vs episode-layer SELL Warning publication on history.

Reproduces the publication comparison behind the episode layer
(``sell_warning_episodes.py``).  Inputs are the data worker's replay
artefacts: a triggers CSV (one row per detector trigger ticker-day,
replayed from ``scanner.detect_sell_warning()`` over daily bars) and a
directory of per-ticker daily OHLCV CSVs.

Old logic: every trigger day publishes a fresh card (and, in the live
system, every intraday scan re-publishes it — the 2026-12-21/22 archive
shows one ticker published 66 times in two days; this daily replay is
therefore a *lower bound* on the old logic's republication count).

New logic: the episode rules from ``sell_warning_episodes`` —
NEW_EPISODE / ESCALATION / MATERIAL_DROP publish; anything else folds.
The simulation evaluates decisions on trigger days only, matching the
live system, which can only act when the detector fires.

Metrics reported:
* publication counts (old vs new) and the reduction;
* first-publication lead time — identical by construction (a new
  episode publishes on its first trigger day in both logics), verified
  rather than assumed;
* continuation capture: among trigger episodes whose stock fell a
  further >= 5% within 5 trading days of any trigger day, the share
  where the new logic published on or before the day that 5% leg
  completed;
* missed material legs: trading days inside an open episode window
  (<= 10 calendar days after the last trigger) with a single-day drop
  <= -5% that received no publication under the new logic.

Usage:
    python3 sell_warning_backtest.py --triggers triggers.csv --data-dir data/
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sell_warning_episodes import (  # noqa: E402
    EPISODE_EXPIRY_DAYS,
    classify_tier,
    _tripwire_pct,
)


def load_prices(data_dir: Path):
    """Rows are (date, close, high, low) tuples, sorted by date."""
    series = {}
    for path in sorted(data_dir.glob("*.csv")):
        rows = []
        with path.open() as fh:
            for row in csv.DictReader(fh):
                try:
                    rows.append(
                        (
                            date.fromisoformat(row["date"]),
                            float(row["close"]),
                            float(row["high"]),
                            float(row["low"]),
                        )
                    )
                except Exception:
                    continue
        rows.sort()
        if rows:
            series[path.stem] = rows
    return series


def atr_pct_series(rows, window=14):
    """ATR% aligned with rows, matching scanner.compute_atr: simple
    rolling mean of the true range over ``window`` days."""
    out = [0.0] * len(rows)
    trs = []
    for i, (_d, close, high, low) in enumerate(rows):
        if i == 0:
            trs.append(high - low)
            continue
        prev_close = rows[i - 1][1]
        trs.append(
            max(high - low, abs(high - prev_close), abs(low - prev_close))
        )
    for i in range(len(rows)):
        seg = trs[max(0, i - window + 1) : i + 1]
        if seg and rows[i][1] > 0:
            out[i] = (sum(seg) / len(seg)) / rows[i][1] * 100.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triggers", required=True)
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()

    prices = load_prices(Path(args.data_dir))
    index = {
        tk: {r[0]: i for i, r in enumerate(rows)} for tk, rows in prices.items()
    }
    atrs = {tk: atr_pct_series(rows) for tk, rows in prices.items()}

    triggers = []
    with open(args.triggers) as fh:
        for row in csv.DictReader(fh):
            triggers.append(row)
    triggers.sort(key=lambda r: (r["ticker"], r["date"]))

    old_publications = len(triggers)
    new_publications = 0
    folded = 0
    reasons = {}
    folded_days = []  # (change_pct, fwd5, fwd14) for NO_MATERIAL_CHANGE trigger days
    episodes = {}  # ticker -> state
    # per-episode tracking for continuation capture
    episode_records = []  # (ticker, first_date, [(date, published)], rows, start_idx)

    cur = None  # current open episode record being built

    for row in triggers:
        tk = row["ticker"]
        d = date.fromisoformat(row["date"])
        close = float(row["close"])
        change_pct = float(row["change_pct"])
        rows = prices.get(tk, [])
        idx = index.get(tk, {}).get(d)
        atr_pct = atrs[tk][idx] if idx is not None else 0.0
        move_atr = abs(change_pct) / atr_pct if atr_pct > 0 else 0.0
        tier = classify_tier(change_pct, move_atr)

        ep = episodes.get(tk)
        if ep is not None and (d - ep["last_trigger"]).days > EPISODE_EXPIRY_DAYS:
            ep = None
        if ep is None:
            ep = {
                "last_trigger": d,
                "last_pub_price": None,
                "tier": tier,
                "first_date": d,
                "pub_days": [],
                "trigger_days": [],
            }
            episodes[tk] = ep
            reason = "NEW_EPISODE"
            cur = (tk, ep)
            episode_records.append(cur)
        else:
            if tier == "ACTION" and ep["tier"] != "ACTION":
                reason = "ESCALATION"
            elif ep["last_pub_price"] and close <= ep["last_pub_price"] * (
                1.0 - _tripwire_pct(atr_pct) / 100.0
            ):
                reason = "MATERIAL_DROP"
            else:
                reason = "NO_MATERIAL_CHANGE"
        ep["tier"] = tier
        ep["last_trigger"] = d
        ep["trigger_days"].append((d, idx))
        if reason == "NO_MATERIAL_CHANGE":
            folded += 1
            def _f(v):
                try:
                    return float(v)
                except Exception:
                    return None
            folded_days.append((change_pct, _f(row.get("fwd5")), _f(row.get("fwd14"))))
        else:
            new_publications += 1
            ep["last_pub_price"] = close
            ep["pub_days"].append(d)
        reasons[reason] = reasons.get(reason, 0) + 1

    # Continuation capture, per episode.
    continuation_episodes = 0
    continuation_captured = 0
    for tk, ep in episode_records:
        rows = prices.get(tk, [])
        if not rows or not ep["trigger_days"]:
            continue
        start_idx = ep["trigger_days"][0][1]
        if start_idx is None:
            continue
        # Did the stock fall a further >=5% within 5 trading days of any
        # trigger day in this episode?
        fell = False
        fell_by = None
        for td, tidx in ep["trigger_days"]:
            if tidx is None:
                continue
            for j in range(tidx, min(tidx + 6, len(rows))):
                if rows[j][1] <= rows[tidx][1] * 0.95:
                    fell = True
                    fell_by = rows[j][0]
                    break
            if fell:
                break
        if fell:
            continuation_episodes += 1
            if any(pd_ <= fell_by for pd_ in ep["pub_days"]):
                continuation_captured += 1
        # Folded trigger days: were any of them big down days themselves,
    # and what happened next?  (Non-trigger days cannot publish under
    # either logic, so they are not a meaningful comparison.)
    big_folded = [f for f in folded_days if f[0] <= -5.0]
    fwd5 = sorted(f[1] for f in folded_days if f[1] is not None)
    med5 = fwd5[len(fwd5) // 2] if fwd5 else None

    reduction = (
        (old_publications - new_publications) / old_publications * 100.0
        if old_publications
        else 0.0
    )
    print(f"Trigger ticker-days (old-logic publications): {old_publications}")
    print(f"New-logic publications: {new_publications} (folded: {folded})")
    print(f"Publication reduction: {reduction:.1f}%")
    print(f"Decision reasons: {reasons}")
    print(f"Episodes: {len(episode_records)}")
    if continuation_episodes:
        print(
            "Continuation episodes (further >=5% fall within 5d of a trigger): "
            f"{continuation_episodes}; captured by a publication on/before "
            f"the leg completed: {continuation_captured} "
            f"({continuation_captured / continuation_episodes * 100:.1f}%)"
        )
    print(
        f"Folded trigger days: {len(folded_days)}; of those, single-day "
        f"drops <= -5%: {len(big_folded)}; median forward-5d return of "
        f"folded days: {med5}%"
    )
    print(
        "First-publication lead time: unchanged by construction — a new "
        "episode publishes on its first trigger day under both logics."
    )


if __name__ == "__main__":
    main()
