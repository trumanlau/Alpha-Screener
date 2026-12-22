"""Episode publication-layer tests using synthetic candidates.

Run with either ``python -m pytest test_sell_warning_episodes.py`` or
plain ``python test_sell_warning_episodes.py``; the latter keeps the
production environment free of a test-only dependency.
"""

from datetime import datetime, timedelta, timezone

from sell_warning_episodes import (
    classify_drop,
    classify_tier,
    decide_publications,
    empty_state,
)

HKT = timezone(timedelta(hours=8))
T0 = datetime(2026, 12, 22, 10, 0, tzinfo=HKT)


def candidate(
    ticker="AAA",
    price=90.0,
    change_pct=-3.0,
    rvol=1.8,
    atr_pct=3.0,
    move_atr=1.0,
    gap_pct=-1.0,
    excess_ret1=-2.0,
    rank=10.0,
):
    return {
        "ticker": ticker,
        "name": ticker,
        "name_zh": ticker,
        "region": "US",
        "price": price,
        "changePct": change_pct,
        "rvol": rvol,
        "_atrPct": atr_pct,
        "_moveAtr": move_atr,
        "_gapPct": gap_pct,
        "_excessRet1": excess_ret1,
        "_sellRank": rank,
    }


def test_new_episode_publishes_immediately():
    published, ongoing, ongoing_cands, _ = decide_publications(
        [candidate()], empty_state(), T0
    )
    assert len(published) == 1
    assert published[0]["publishReason"] == "NEW_EPISODE"
    assert published[0]["riskTier"] == "WARNING"
    assert published[0]["episodeDay"] == 1
    assert ongoing == [] and ongoing_cands == []


def test_extreme_crash_publishes_as_action_with_event_annotation():
    # VKTX-shaped: single-day -27.7% event repricing.
    published, _, _, _ = decide_publications(
        [candidate(price=28.0, change_pct=-27.7, move_atr=6.0, gap_pct=-12.0, excess_ret1=-27.0)],
        empty_state(),
        T0,
    )
    assert len(published) == 1
    assert published[0]["riskTier"] == "ACTION"
    assert published[0]["dropClass"] == "EVENT_SHOCK"


def test_repeat_without_material_change_is_folded_not_republished():
    state = empty_state()
    published, _, _, state = decide_publications([candidate()], state, T0)
    assert len(published) == 1
    # Same day, later scan, near-identical price: no fresh card.
    published, ongoing, ongoing_cands, state = decide_publications(
        [candidate(price=89.6)], state, T0 + timedelta(minutes=30)
    )
    assert published == []
    assert len(ongoing) == 1 and ongoing[0]["foldReason"] == "NO_MATERIAL_CHANGE"
    assert len(ongoing_cands) == 1  # still recorded downstream


def test_material_drop_tripwire_republishes():
    state = empty_state()
    _, _, _, state = decide_publications([candidate(price=90.0)], state, T0)
    # ATR% is 3.0, so the tripwire is max(3%, 0.75*3%)=3% below 90 = 87.3.
    published, ongoing, _, state = decide_publications(
        [candidate(price=88.0)], state, T0 + timedelta(days=1)
    )
    assert published == [] and len(ongoing) == 1
    published, _, _, state = decide_publications(
        [candidate(price=87.0)], state, T0 + timedelta(days=2)
    )
    assert len(published) == 1
    assert published[0]["publishReason"] == "MATERIAL_DROP"
    assert published[0]["episodeDay"] == 3


def test_marginal_new_low_is_folded_but_flagged():
    state = empty_state()
    _, _, _, state = decide_publications([candidate(price=90.0)], state, T0)
    # A new episode low only -1.7% below the last published price is
    # inside the tripwire: folded, but the ongoing entry flags it.
    published, ongoing, _, _ = decide_publications(
        [candidate(price=88.5, rvol=2.0)], state, T0 + timedelta(days=1)
    )
    assert published == []
    assert len(ongoing) == 1
    assert ongoing[0]["newLowToday"] is True


def test_escalation_to_action_republishes():
    state = empty_state()
    _, _, _, state = decide_publications([candidate(price=90.0)], state, T0)
    published, _, _, _ = decide_publications(
        [candidate(price=89.0, change_pct=-16.0, move_atr=5.0)],
        state,
        T0 + timedelta(days=1),
    )
    assert len(published) == 1
    assert published[0]["publishReason"] == "ESCALATION"
    assert published[0]["riskTier"] == "ACTION"


def test_episode_expiry_makes_next_trigger_news_again():
    state = empty_state()
    _, _, _, state = decide_publications([candidate()], state, T0)
    published, _, _, _ = decide_publications(
        [candidate()], state, T0 + timedelta(days=11)
    )
    assert len(published) == 1
    assert published[0]["publishReason"] == "NEW_EPISODE"
    assert published[0]["episodeDay"] == 1


def test_publish_cap_folds_overflow_with_reason():
    cands = [candidate(ticker=f"T{i}", rank=float(i)) for i in range(8)]
    published, ongoing, ongoing_cands, _ = decide_publications(cands, empty_state(), T0)
    assert len(published) == 6
    assert len(ongoing) == 2
    assert all(o["foldReason"] == "CAP" for o in ongoing)
    assert len(ongoing_cands) == 2


def test_every_decision_is_logged():
    state = empty_state()
    _, _, _, state = decide_publications([candidate()], state, T0)
    _, _, _, state = decide_publications(
        [candidate(price=89.6)], state, T0 + timedelta(minutes=30)
    )
    reasons = [e["reason"] for e in state["log"]]
    assert reasons == ["NEW_EPISODE", "NO_MATERIAL_CHANGE"]


def test_tier_and_drop_classification():
    assert classify_tier(-16.0, 1.0) == "ACTION"
    assert classify_tier(-3.0, 4.5) == "ACTION"
    assert classify_tier(-9.0, 2.6) == "ACTION"
    assert classify_tier(-9.0, 2.0) == "WARNING"
    assert classify_tier(-3.0, 1.0) == "WARNING"
    assert classify_drop(-11.0, -1.0, -2.0) == "EVENT_SHOCK"
    assert classify_drop(-6.0, -6.0, -6.0) == "EVENT_SHOCK"
    assert classify_drop(-6.0, -6.0, -2.0) is None
    assert classify_drop(-3.0, -1.0, -2.0) is None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
