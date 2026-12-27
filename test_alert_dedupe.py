"""Email alert de-duplication tests using synthetic alert sets.

Run with either ``python -m pytest test_alert_dedupe.py`` or plain
``python test_alert_dedupe.py``; the latter keeps the production
environment free of a test-only dependency.
"""

from alert_dedupe import (
    empty_state,
    plan_buy_alerts,
    plan_exit_alerts,
    plan_macro_warnings,
    seed_state,
)

MIN_CONV = 8.0


def sig(ticker="META", strategy="20D Trend", conviction=9.9, price=700.0, region="US"):
    return {
        "ticker": ticker,
        "strategy": strategy,
        "conviction": conviction,
        "price": price,
        "region": region,
    }


def risk(level, score):
    return {"level": level, "score": score, "breadth50": 50.0,
            "reasons_en": [], "reasons_zh": [], "action_en": "", "action_zh": ""}


def commit_buy(state, signals, regions=("US",)):
    to_send, new_buy = plan_buy_alerts(state, signals, MIN_CONV, list(regions))
    state["buy"] = new_buy
    return to_send


def commit_macro(state, market_risk, regions=("US", "HK")):
    to_send, new_macro = plan_macro_warnings(state, market_risk, list(regions))
    state["macro"] = new_macro
    return to_send


# ---------------------------------------------------------------- buy alerts

def test_new_buy_alert_sends_immediately():
    state = empty_state()
    to_send = commit_buy(state, [sig()])
    assert [s["ticker"] for s in to_send] == ["META"]


def test_same_buy_alert_two_runs_sends_once():
    state = empty_state()
    first = commit_buy(state, [sig()])
    second = commit_buy(state, [sig()])
    assert len(first) == 1
    assert second == []


def test_zero_new_alerts_sends_nothing():
    state = empty_state()
    assert commit_buy(state, []) == []
    assert commit_buy(state, [sig(conviction=7.9)]) == []  # below threshold


def test_disappeared_then_returning_alert_sends_again():
    state = empty_state()
    assert len(commit_buy(state, [sig()])) == 1
    # Drops below the alert threshold -> pruned from state.
    assert commit_buy(state, [sig(conviction=7.5)]) == []
    assert state["buy"] == {}
    # Returns above threshold -> treated as brand new.
    assert len(commit_buy(state, [sig()])) == 1


def test_small_conviction_drift_does_not_resend():
    state = empty_state()
    commit_buy(state, [sig(conviction=9.0)])
    assert commit_buy(state, [sig(conviction=9.3)]) == []


def test_conviction_move_of_one_point_resends():
    state = empty_state()
    commit_buy(state, [sig(conviction=9.0)])
    assert len(commit_buy(state, [sig(conviction=10.0)])) == 1


def test_drift_accumulates_against_last_emailed_fingerprint():
    state = empty_state()
    commit_buy(state, [sig(conviction=9.0)])
    assert commit_buy(state, [sig(conviction=9.4)]) == []
    assert commit_buy(state, [sig(conviction=9.8)]) == []
    # 9.0 -> 10.1 is +1.1 vs the last *emailed* fingerprint, so it sends
    # even though each individual step was < 1.0.
    assert len(commit_buy(state, [sig(conviction=10.1)])) == 1


def test_price_move_of_six_percent_resends():
    state = empty_state()
    commit_buy(state, [sig(price=700.0)])
    assert commit_buy(state, [sig(price=728.0)]) == []       # +4.0%: silent
    assert len(commit_buy(state, [sig(price=742.0)])) == 1   # +6.0% vs emailed


def test_strategy_change_resends():
    state = empty_state()
    commit_buy(state, [sig(strategy="20D Trend")])
    assert len(commit_buy(state, [sig(strategy="RS Pullback")])) == 1


def test_pruning_is_scoped_to_scanned_regions():
    state = empty_state()
    commit_buy(state, [sig(ticker="META", region="US"),
                       sig(ticker="0700.HK", region="HK")], regions=("US", "HK"))
    # HK-only run: the US entry must survive untouched.
    commit_buy(state, [sig(ticker="0700.HK", region="HK")], regions=("HK",))
    assert "META" in state["buy"]
    # US run without META: now it is pruned.
    commit_buy(state, [], regions=("US",))
    assert "META" not in state["buy"]
    assert "0700.HK" in state["buy"]


# ------------------------------------------------------------ market warnings

def test_macro_first_amber_sends_then_stays_silent():
    state = empty_state()
    first = commit_macro(state, {"US": risk("AMBER", 50), "HK": risk("GREEN", 20)})
    assert [w["region"] for w in first] == ["US"]
    assert commit_macro(state, {"US": risk("AMBER", 50), "HK": risk("GREEN", 20)}) == []


def test_macro_small_score_move_does_not_resend():
    state = empty_state()
    commit_macro(state, {"US": risk("AMBER", 50)})
    assert commit_macro(state, {"US": risk("AMBER", 59)}) == []


def test_macro_score_move_of_ten_resends():
    state = empty_state()
    commit_macro(state, {"US": risk("AMBER", 50)})
    assert len(commit_macro(state, {"US": risk("AMBER", 60)})) == 1


def test_macro_level_change_resends():
    state = empty_state()
    commit_macro(state, {"US": risk("AMBER", 50)})
    sent = commit_macro(state, {"US": risk("RED", 72)})
    assert len(sent) == 1 and sent[0]["level"] == "RED"


def test_macro_green_resets_so_next_amber_is_new():
    state = empty_state()
    commit_macro(state, {"US": risk("AMBER", 50)})
    assert commit_macro(state, {"US": risk("GREEN", 30)}) == []
    assert state["macro"] == {}
    assert len(commit_macro(state, {"US": risk("AMBER", 48)})) == 1


# --------------------------------------------------------------- exit episodes

def test_exit_episode_sends_once_while_condition_holds():
    state = empty_state()
    send, new_exit = plan_exit_alerts(state, ["0700.HK:STOP-LOSS EXIT"])
    state["exit"] = new_exit
    assert send == ["0700.HK:STOP-LOSS EXIT"]
    send, new_exit = plan_exit_alerts(state, ["0700.HK:STOP-LOSS EXIT"])
    state["exit"] = new_exit
    assert send == []


def test_exit_episode_resets_when_condition_disappears():
    state = empty_state()
    _, state["exit"] = plan_exit_alerts(state, ["0700.HK:STOP-LOSS EXIT"])
    _, state["exit"] = plan_exit_alerts(state, [])
    assert state["exit"] == []
    send, _ = plan_exit_alerts(state, ["0700.HK:STOP-LOSS EXIT"])
    assert send == ["0700.HK:STOP-LOSS EXIT"]


def test_exit_action_escalation_is_a_new_alert():
    state = empty_state()
    _, state["exit"] = plan_exit_alerts(state, ["0700.HK:TAKE-PROFIT T1"])
    send, _ = plan_exit_alerts(state, ["0700.HK:TAKE-PROFIT T2"])
    assert send == ["0700.HK:TAKE-PROFIT T2"]


# -------------------------------------------------------------------- seeding

def test_seed_from_signals_payload_suppresses_standing_alerts():
    payload = {
        "signals": [sig("META", conviction=9.9, price=737.74),
                    sig("NVDA", conviction=8.4, price=180.0),
                    sig("WEAK", conviction=7.0)],
        "market_risk": {"US": risk("GREEN", 10), "HK": risk("AMBER", 50)},
    }
    state = seed_state(payload, MIN_CONV)
    assert set(state["buy"]) == {"META", "NVDA"}
    assert state["macro"] == {"HK": {"level": "AMBER", "score": 50.0}}
    # First post-deploy run with the same standing list sends nothing.
    assert commit_buy(state, payload["signals"]) == []
    assert commit_macro(state, payload["market_risk"]) == []


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
