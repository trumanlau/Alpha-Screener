"""Unit tests for js/lifecycle_stats.js, the pure summary math behind
history.html (the 訊號追蹤 page).

The JS functions are exercised through node and cross-checked against
signal_lifecycle.py's own _return_pct / _r_multiple, so the page can never
drift from the ledger's direction convention: stored return_pct is already
direction-adjusted (a SELL Warning loses when the stock rises).

Run with either ``python -m pytest test_lifecycle_stats.py`` or plain
``python test_lifecycle_stats.py``. Tests skip cleanly when node is absent.
"""

import json
import shutil
import subprocess
from pathlib import Path

from signal_lifecycle import _r_multiple, _return_pct

JS_PATH = Path(__file__).with_name("js") / "lifecycle_stats.js"
NODE = shutil.which("node")

_RUNNER = """
const LS = require(process.argv[1]);
let input = "";
process.stdin.on("data", (d) => (input += d)).on("end", () => {
  const req = JSON.parse(input);
  const out = {};
  if (req.closed) out.summary = LS.summarise(req.closed);
  if (req.open) out.counts = LS.countByStatus(req.open);
  if (req.prov) {
    out.prov = req.prov.map(([record, price]) => ({
      ret: LS.returnPctAt(record, price),
      r: LS.rMultipleAt(record, price),
    }));
  }
  if (req.dist) {
    out.dist = req.dist.map(([record, price]) => LS.distanceToStopPct(record, price));
  }
  if (req.labels) out.labels = LS.STATUS_LABELS;
  console.log(JSON.stringify(out));
});
"""


def _run_js(payload):
    if NODE is None:
        try:
            import pytest

            pytest.skip("node not available")
        except ImportError:
            print("SKIP: node not available")
            return None
    proc = subprocess.run(
        [NODE, "-e", _RUNNER, str(JS_PATH)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    return json.loads(proc.stdout)


def _closed(ticker, direction, entry, stop, return_pct, r_multiple):
    return {
        "ticker": ticker,
        "direction": direction,
        "entry_price": entry,
        "stop": stop,
        "return_pct": return_pct,
        "r_multiple": r_multiple,
    }


# Fixture set: two LONG wins/losses, the real NVO SELL-Warning shape (stock
# rose after the warning, so the signal lost), a winning SELL, and one record
# whose stop equals its entry so it carries no R.
FIXTURE_CLOSED = [
    _closed("AAA", "LONG", 100.0, 92.0, 8.0, 1.0),
    _closed("BBB", "LONG", 50.0, 47.0, -6.0, -1.0),
    _closed("NVO", "SELL", 38.52, 40.22, -4.57, -1.04),
    _closed("CCC", "SELL", 200.0, 210.0, 5.0, 1.0),
    _closed("DDD", "LONG", 80.0, 80.0, 2.0, None),
]


def test_summary_win_rate_and_averages():
    out = _run_js({"closed": FIXTURE_CLOSED})
    if out is None:
        return
    s = out["summary"]
    assert s["closedCount"] == 5
    assert s["scoredCount"] == 5
    assert s["wins"] == 3  # AAA, CCC, DDD have return_pct > 0
    assert s["winRate"] == 60.0
    # (8 - 6 - 4.57 + 5 + 2) / 5 = 0.886 -> 0.89
    assert s["avgReturn"] == 0.89
    # R stats ignore the null-R record: (1 - 1 - 1.04 + 1) / 4 = -0.01
    assert s["rCount"] == 4
    assert s["avgR"] == -0.01
    assert s["totalR"] == -0.04


def test_summary_empty_is_null_not_zero():
    out = _run_js({"closed": []})
    if out is None:
        return
    s = out["summary"]
    assert s["closedCount"] == 0
    assert s["winRate"] is None
    assert s["avgReturn"] is None
    assert s["avgR"] is None
    assert s["totalR"] is None


def test_provisional_figures_match_python_direction_convention():
    long_rec = {"direction": "LONG", "entry_price": 100.0, "stop": 92.0}
    sell_rec = {"direction": "SELL", "entry_price": 38.52, "stop": 40.22}
    # The live VKTX SELL Warning (Truman's anchor, 2026-12-29): entry 29.73,
    # last observed 28.355 — the stock FELL after the warning, so the short
    # view must show a POSITIVE return (+4.62%), never the raw -4.62%.
    vktx_rec = {"direction": "SELL", "entry_price": 29.73, "stop": 32.10}
    cases = [
        (long_rec, 110.0),   # LONG up 10%
        (long_rec, 92.0),    # LONG at stop -> -8%, -1R
        (sell_rec, 40.28),   # the real NVO exit: stock rose, signal lost
        (sell_rec, 36.37),   # SELL target zone: stock fell, signal won
        (vktx_rec, 28.355),  # VKTX anchor: fell -> short view positive
        (vktx_rec, 28.36),   # same anchor at the rounded display price
    ]
    out = _run_js({"prov": cases})
    if out is None:
        return
    for (record, price), got in zip(cases, out["prov"]):
        assert got["ret"] == _return_pct(record, price), (record, price, got)
        assert got["r"] == _r_multiple(record, price), (record, price, got)
    # And the headline expectations, spelled out:
    assert out["prov"][0] == {"ret": 10.0, "r": 1.25}
    assert out["prov"][2] == {"ret": -4.57, "r": -1.04}
    assert out["prov"][4] == {"ret": 4.62, "r": 0.58}
    assert out["prov"][5] == {"ret": 4.61, "r": 0.58}


def test_provisional_edge_cases():
    out = _run_js(
        {
            "prov": [
                ({"direction": "LONG", "entry_price": 80.0, "stop": 80.0}, 88.0),
                ({"direction": "LONG", "entry_price": 100.0, "stop": 92.0}, None),
            ]
        }
    )
    if out is None:
        return
    # Stop == entry gives no risk distance: return still computes, R is null.
    assert out["prov"][0] == {"ret": 10.0, "r": None}
    # Missing price: both null (page shows a dash, never a fabricated 0).
    assert out["prov"][1] == {"ret": None, "r": None}


def test_distance_to_stop_is_direction_aware():
    meta = {"direction": "LONG", "entry_price": 742.01, "stop": 681.76}
    sell = {"direction": "SELL", "entry_price": 38.52, "stop": 40.22}
    out = _run_js(
        {
            "dist": [
                (meta, 729.09),   # LONG: (729.09-681.76)/729.09 = 6.49% room
                (meta, 681.76),   # at the stop -> 0
                (sell, 40.28),    # short stop sits above: already through -> -0.15
                (sell, 38.52),    # at entry: (40.22-38.52)/38.52 = 4.41% room
                (meta, None),     # missing price -> null
            ]
        }
    )
    if out is None:
        return
    assert out["dist"] == [6.49, 0.0, -0.15, 4.41, None]


def test_open_status_labels_all_just_tracking():
    out = _run_js({"labels": True})
    if out is None:
        return
    labels = out["labels"]
    # From the user's point of view every open setup is simply 跟進中 —
    # a signal that left the live list has not "disappeared".
    assert labels["ACTIVE"] == "跟進中"
    assert labels["FADING"] == "跟進中"
    assert labels["T1_HIT"] == "跟進中"
    assert labels["CLOSED"] == "已完結"
    assert all("已消失" not in v for v in labels.values())


def test_count_by_status():
    open_records = [
        {"status": "ACTIVE"},
        {"status": "ACTIVE"},
        {"status": "FADING"},
        {"status": "T1_HIT"},
        {"status": "SOMETHING_ELSE"},
    ]
    out = _run_js({"open": open_records})
    if out is None:
        return
    assert out["counts"] == {
        "ACTIVE": 2,
        "FADING": 1,
        "T1_HIT": 1,
        "other": 1,
        "total": 5,
    }


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} lifecycle stats tests passed")
