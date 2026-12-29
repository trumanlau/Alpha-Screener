/* Pure summary math for the signal lifecycle ledger (used by history.html).
 *
 * The conventions mirror signal_lifecycle.py exactly: return_pct / r_multiple stored
 * in data/signal_lifecycle.json are already direction-adjusted — a SELL
 * Warning loses when the stock rises — so this module never flips a sign on
 * a stored figure. Provisional figures for still-open records are recomputed
 * from last_price with the same two formulas the Python layer uses.
 *
 * UMD wrapper: in the browser it lands on window.LifecycleStats; under node
 * it is a CommonJS module so test_lifecycle_stats.py can exercise it.
 */
(function (root, factory) {
  var api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.LifecycleStats = api;
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function isShort(direction) {
    var d = String(direction || "LONG").toUpperCase();
    return d === "BEAR" || d === "SELL" || d === "SHORT";
  }

  function round2(x) {
    return Math.round(x * 100) / 100;
  }

  /* Direction-adjusted return % of `price` versus the record's entry.
     Mirrors signal_lifecycle._return_pct. Null when it cannot be computed. */
  function returnPctAt(record, price) {
    if (!record || price === null || price === undefined) return null;
    var entry = Number(record.entry_price);
    var p = Number(price);
    if (!entry || !isFinite(p)) return null;
    var raw = (p / entry - 1.0) * 100.0;
    return round2(isShort(record.direction) ? -raw : raw);
  }

  /* Direction-adjusted R multiple of `price` versus entry, with the
     entry-to-stop distance as 1R. Mirrors signal_lifecycle._r_multiple.
     Null when the stop gives no risk distance. */
  function rMultipleAt(record, price) {
    if (!record || price === null || price === undefined) return null;
    var entry = Number(record.entry_price);
    var stop = Number(record.stop);
    var p = Number(price);
    if (!isFinite(entry) || !isFinite(stop) || !isFinite(p)) return null;
    var risk = Math.abs(entry - stop);
    if (risk <= 0) return null;
    var gain = isShort(record.direction) ? entry - p : p - entry;
    return round2(gain / risk);
  }

  /* Room left before the stop is hit, as % of `price`, direction-aware:
     positive means the setup still has that much room, negative means the
     price is already through the stop. For a LONG the stop sits below the
     price; for a short (SELL Warning) it sits above. Null when the stop or
     price is missing. */
  function distanceToStopPct(record, price) {
    if (!record || price === null || price === undefined) return null;
    var stop = Number(record.stop);
    var p = Number(price);
    if (!isFinite(stop) || !isFinite(p) || !p) return null;
    var room = isShort(record.direction) ? (stop - p) / p : (p - stop) / p;
    return round2(room * 100.0);
  }

  function mean(values) {
    if (!values.length) return null;
    var sum = 0;
    for (var i = 0; i < values.length; i++) sum += values[i];
    return sum / values.length;
  }

  /* Summary over closed records, using the stored (already
     direction-adjusted) return_pct / r_multiple verbatim. Averages ignore
     records whose figure is missing; win rate counts return_pct > 0.
     Every figure is null when there is nothing to average, so the page can
     show a dash instead of a fabricated 0. */
  function summarise(closed) {
    var records = Array.isArray(closed) ? closed : [];
    var returns = [];
    var rs = [];
    var wins = 0;
    records.forEach(function (r) {
      if (typeof r.return_pct === "number" && isFinite(r.return_pct)) {
        returns.push(r.return_pct);
        if (r.return_pct > 0) wins += 1;
      }
      if (typeof r.r_multiple === "number" && isFinite(r.r_multiple)) {
        rs.push(r.r_multiple);
      }
    });
    var avgR = mean(rs);
    var totalR = null;
    if (rs.length) {
      totalR = 0;
      rs.forEach(function (v) { totalR += v; });
      totalR = round2(totalR);
    }
    return {
      closedCount: records.length,
      scoredCount: returns.length,
      wins: wins,
      winRate: returns.length ? round2((wins / returns.length) * 100) : null,
      avgReturn: returns.length ? round2(mean(returns)) : null,
      avgR: avgR === null ? null : round2(avgR),
      totalR: totalR,
      rCount: rs.length
    };
  }

  /* Open-record counts by status (data-level split, kept for tests and
     debugging). ACTIVE = still emitted by the scanner, FADING = no longer
     emitted but still followed to an outcome, T1_HIT = first target
     reached and still followed. The UI does not show this split: every
     open record is simply labelled 跟進中 (see STATUS_LABELS). */
  function countByStatus(open) {
    var counts = { ACTIVE: 0, FADING: 0, T1_HIT: 0, other: 0, total: 0 };
    (Array.isArray(open) ? open : []).forEach(function (r) {
      counts.total += 1;
      if (Object.prototype.hasOwnProperty.call(counts, r.status)) {
        counts[r.status] += 1;
      } else {
        counts.other += 1;
      }
    });
    return counts;
  }

  var EXIT_REASON_LABELS = {
    STOP_HIT: "止蝕",
    T2_HIT: "達目標",
    EXPIRED: "到期",
    EXPIRED_AFTER_T1: "達目標一後到期",
    CLEARED_REBOUND: "反彈解除",
    FOLLOWED_THROUGH: "跟進完成",
    DATA_DROPOUT_CONFIRMED: "數據中斷"
  };

  /* Every still-open record is just 跟進中 from the user's point of view:
     a setup whose signal left the live list has NOT disappeared — its
     stop and targets are still live and it is followed to an outcome.
     Only closed records get their own word （已完結， with the exit reason
     spelled out in EXIT_REASON_LABELS). */
  var STATUS_LABELS = {
    ACTIVE: "跟進中",
    FADING: "跟進中",
    T1_HIT: "跟進中",
    CLOSED: "已完結"
  };

  function directionLabel(direction) {
    if (isShort(direction)) {
      return String(direction || "").toUpperCase() === "SELL" ? "賣出預警" : "看跌";
    }
    return "做多";
  }

  return {
    isShort: isShort,
    returnPctAt: returnPctAt,
    rMultipleAt: rMultipleAt,
    distanceToStopPct: distanceToStopPct,
    summarise: summarise,
    countByStatus: countByStatus,
    EXIT_REASON_LABELS: EXIT_REASON_LABELS,
    STATUS_LABELS: STATUS_LABELS,
    directionLabel: directionLabel
  };
});
