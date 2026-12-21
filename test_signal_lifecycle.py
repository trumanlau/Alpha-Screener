"""Lifecycle tests using synthetic scans.

Run with either ``python -m pytest test_signal_lifecycle.py`` or plain
``python test_signal_lifecycle.py``; the latter keeps the production
environment free of a test-only dependency.
"""

from datetime import datetime, timedelta, timezone

from signal_lifecycle import DATA_DROPOUT_SCANS, empty_state, lifecycle_payload, update_lifecycle

HKT = timezone(timedelta(hours=8))
T0 = datetime(2026, 12, 21, 9, 30, tzinfo=HKT)


def signal(ticker="AAA", strategy="Oversold Reversal", price=100.0, region="US", direction="LONG", conviction=7.6):
    short = direction in {"BEAR", "SELL"}
    return {
        "ticker": ticker,
        "name": ticker,
        "region": region,
        "currency": "USD",
        "strategy": strategy,
        "direction": direction,
        "price": price,
        "conviction": conviction,
        "entryLow": price * 0.994,
        "entryHigh": price * 1.006,
        "stopLoss": 108.0 if short else 92.0,
        "target1": 94.0 if short else 108.0,
        "target2": 88.0 if short else 116.0,
        "factors": [{"label": "Stretch / Entry", "score": 8.0}],
        "mlWinProb": 64.0,
    }


def test_disappearance_becomes_fading_then_stop_outcome_is_recorded():
    state = update_lifecycle(empty_state(), [signal()], {"AAA": 100}, ["US"], T0)
    assert state["open"][0]["status"] == "ACTIVE"

    # The strategy condition no longer emits AAA.  That alone must not delete it.
    state = update_lifecycle(state, [], {"AAA": 97}, ["US"], T0 + timedelta(minutes=15))
    assert state["open"][0]["status"] == "FADING"
    assert state["open"][0]["absent_count"] == 1

    state = update_lifecycle(state, [], {"AAA": 91.5}, ["US"], T0 + timedelta(minutes=30))
    assert state["open"] == []
    closed = state["closed"][0]
    assert closed["exit_reason"] == "STOP_HIT"
    assert closed["entry_score"] == 7.6
    assert closed["r_multiple"] == -1.06


def test_repeated_signal_does_not_reset_entry_and_t1_keeps_tracking():
    state = update_lifecycle(empty_state(), [signal()], {"AAA": 100}, ["US"], T0)
    later = signal(price=104, conviction=7.1)
    state = update_lifecycle(state, [later], {"AAA": 104}, ["US"], T0 + timedelta(days=1))
    assert len(state["open"]) == 1
    assert state["open"][0]["entry_price"] == 100
    assert state["open"][0]["seen_count"] == 2

    state = update_lifecycle(state, [], {"AAA": 109}, ["US"], T0 + timedelta(days=2))
    assert state["open"][0]["status"] == "T1_HIT"
    state = update_lifecycle(state, [], {"AAA": 117}, ["US"], T0 + timedelta(days=3))
    assert state["closed"][0]["exit_reason"] == "T2_HIT"
    assert state["closed"][0]["t1_hit_at"] is not None


def test_sell_warning_cleared_by_rebound_keeps_max_drawdown():
    warning = signal(ticker="SPOT", strategy="SELL Warning", direction="SELL", conviction=8.1)
    state = update_lifecycle(empty_state(), [warning], {"SPOT": 100}, ["US"], T0)
    state = update_lifecycle(state, [], {"SPOT": 96}, ["US"], T0 + timedelta(days=1))
    state = update_lifecycle(state, [], {"SPOT": 109}, ["US"], T0 + timedelta(days=2))
    closed = state["closed"][0]
    assert closed["exit_reason"] == "CLEARED_REBOUND"
    assert closed["max_drawdown_pct"] == -4.0


def test_time_expiry_and_other_region_are_isolated():
    state = update_lifecycle(
        empty_state(),
        [signal(), signal(ticker="0700.HK", region="HK")],
        {"AAA": 100, "0700.HK": 100},
        ["US", "HK"],
        T0,
    )
    # A US-only run must not age, fade or close the HK record.
    state = update_lifecycle(state, [], {"AAA": 101}, ["US"], T0 + timedelta(days=14))
    assert [r["ticker"] for r in state["open"]] == ["0700.HK"]
    assert state["open"][0]["absent_count"] == 0
    assert state["closed"][0]["exit_reason"] == "EXPIRED"


def test_data_dropout_needs_confirmation_and_old_run_cannot_roll_back():
    state = update_lifecycle(empty_state(), [signal()], {"AAA": 100}, ["US"], T0)
    for i in range(1, DATA_DROPOUT_SCANS):
        state = update_lifecycle(state, [], {}, ["US"], T0 + timedelta(minutes=15 * i))
    assert len(state["open"]) == 1
    state = update_lifecycle(state, [], {}, ["US"], T0 + timedelta(minutes=15 * DATA_DROPOUT_SCANS))
    assert state["closed"][0]["exit_reason"] == "DATA_DROPOUT_CONFIRMED"

    # Replaying an older queued scan changes nothing.
    replayed = update_lifecycle(state, [signal()], {"AAA": 100}, ["US"], T0)
    assert replayed == state


def test_missing_or_corrupt_state_starts_clean_and_payload_is_additive():
    state = update_lifecycle(None, [signal()], {"AAA": 100}, ["US"], T0)
    assert state["version"] == 1
    payload = lifecycle_payload(state)
    assert set(payload) == {"version", "last_scan_at", "open", "recently_closed"}


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} lifecycle tests passed")
