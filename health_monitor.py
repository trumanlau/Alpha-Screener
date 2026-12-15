#!/usr/bin/env python3
"""
Alpha-Screener Quant Ops Watchdog, Daily Telemetry Ledger & Auto-Ticketing System.

Features:
  - Records daily scan & signal telemetry to data/daily_telemetry.json (last 90 days)
  - Detects 5 production abnormalities:
      1. OPS-DOWN    (P1): Missing HK/US scans or stale feed > 75m during open hours
      2. DATA-OUTAGE (P1): < 80% watchlist tickers downloaded or benchmark missing
      3. SIG-FLOOD   (P2): Too noisy (>= 18 buys/day OR > 3x 14D median & >= 10 buys, outside VIX>=28 panic)
      4. SIG-DROUGHT (P2): Too strict (0 high-conv >=8.0 buys for 5 straight BULL days, or 0 total buys for 4 non-bear days)
      5. ML-DRIFT    (P3): Weekly ML retrain rejected 2x in a row, or core strategy throttled (< 1.05 PF)
  - Automatically opens deduplicated GitHub Issues (label: ops-ticket), emails via Resend/SMTP,
    and auto-closes P1 outages upon clean recovery.
  - Publishes [RSI-EVOLUTION] summary tickets when Sunday's RSI tournament promotes a new generation.

Usage:
  python health_monitor.py --mode scan          # Called after scanner.py in scan.yml
  python health_monitor.py --mode watchdog      # Called independently in watchdog.yml
  python health_monitor.py --mode rsi-report    # Called after train_ml.py in retrain.yml
  python health_monitor.py --mode scan --dry-run
"""

import argparse
import json
import os
import smtplib
import statistics
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytz

HKT = pytz.timezone("Asia/Hong_Kong")
US_EAST = pytz.timezone("America/New_York")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

SIGNALS_PATH = DATA_DIR / "signals.json"
TELEMETRY_PATH = DATA_DIR / "daily_telemetry.json"
AUDIT_LOG_PATH = DATA_DIR / "ml_audit_log.json"
OPS_STATE_PATH = DATA_DIR / "ops_ticket_state.json"

VALID_BUY_STRATS = {"Oversold Reversal", "RS Pullback", "BB Squeeze", "20D Trend", "HK Bear CBBC"}
CORE_STRATEGIES = {"Oversold Reversal", "20D Trend"}


def load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# =============================================================================
# GITHUB ISSUES API (Native Free IT Ticket System)
# =============================================================================
def gh_request(method: str, endpoint: str, body: Optional[Dict[str, Any]] = None) -> Optional[Any]:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "trumanlau/Alpha-Screener").strip()
    if not token:
        return None
    url = f"https://api.github.com/repos/{repo}{endpoint}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "AlphaScreener-OpsWatchdog/1.0",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
            return json.loads(raw) if raw else {}
    except Exception as exc:
        print(f"[OPS GH API ERROR] {method} {endpoint}: {exc}")
        return None


def list_open_ops_issues() -> List[Dict[str, Any]]:
    res = gh_request("GET", "/issues?state=open&labels=ops-ticket&per_page=30")
    return res if isinstance(res, list) else []


def ensure_label(name: str, color: str, desc: str) -> None:
    gh_request("POST", "/labels", {"name": name, "color": color, "description": desc})


def open_or_update_ticket(
    code: str,
    severity: str,
    title: str,
    body_md: str,
    open_issues: List[Dict[str, Any]],
    dry_run: bool,
    now_hkt: datetime,
) -> Tuple[Optional[str], bool]:
    """Create a deduplicated GitHub Issue for [code] or comment if already open. Returns (url, is_new)."""
    tag = f"[{code}]"
    existing = next((iss for iss in open_issues if tag in str(iss.get("title", ""))), None)
    if dry_run:
        action = "UPDATE EXISTING" if existing else "CREATE NEW"
        print(f"[OPS DRY-RUN] Would {action} ticket: {tag} {title}")
        return (existing.get("html_url") if existing else f"dry-run://{code}"), (existing is None)

    if existing:
        # Avoid spamming comments on repeated 15-min runs; comment at most once every 6 hours
        num = existing["number"]
        updated_at = str(existing.get("updated_at") or existing.get("created_at") or "")
        should_comment = True
        if updated_at:
            try:
                upd_dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00")).astimezone(HKT)
                if now_hkt - upd_dt < timedelta(hours=6):
                    should_comment = False
            except Exception:
                pass
        if should_comment:
            gh_request(
                "POST",
                f"/issues/{num}/comments",
                {"body": f"**Update ({now_hkt.strftime('%Y-%m-%d %H:%M HKT')}):** Condition still active.\n\n{body_md}"},
            )
            print(f"[OPS TICKET] Updated existing Issue #{num}: {tag}")
        else:
            print(f"[OPS TICKET] Existing Issue #{num} ({tag}) already open (<6h); suppressing repeat comment/email.")
        return existing.get("html_url"), False

    ensure_label("ops-ticket", "d93f0b", "Automated Alpha-Screener Quant Ops abnormality ticket")
    sev_color = "b60205" if severity == "P1" else ("fbca04" if severity == "P2" else "0e8a16")
    ensure_label(severity, sev_color, f"Severity {severity}")

    created = gh_request(
        "POST",
        "/issues",
        {
            "title": f"{tag} ({severity}) {title}",
            "body": body_md,
            "labels": ["ops-ticket", severity],
        },
    )
    if isinstance(created, dict) and created.get("html_url"):
        print(f"[OPS TICKET] Created Issue #{created.get('number')}: {created.get('html_url')}")
        return created.get("html_url"), True
    return None, False


def auto_close_ticket(code: str, resolution_note: str, open_issues: List[Dict[str, Any]], dry_run: bool, now_hkt: datetime) -> None:
    tag = f"[{code}]"
    existing = next((iss for iss in open_issues if tag in str(iss.get("title", ""))), None)
    if not existing:
        return
    if dry_run:
        print(f"[OPS DRY-RUN] Would auto-close Issue #{existing.get('number')} ({tag}): {resolution_note}")
        return
    num = existing["number"]
    gh_request(
        "POST",
        f"/issues/{num}/comments",
        {"body": f"**Auto-Resolved ({now_hkt.strftime('%Y-%m-%d %H:%M HKT')}):** {resolution_note}"},
    )
    gh_request("PATCH", f"/issues/{num}", {"state": "closed"})
    print(f"[OPS TICKET] Auto-closed Issue #{num} ({tag})")


def send_ops_email(alerts: List[Dict[str, Any]], now_hkt: datetime, dry_run: bool) -> bool:
    if dry_run or not alerts:
        return False
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    smtp_email = os.environ.get("SMTP_EMAIL", "").strip()
    smtp_pass = os.environ.get("SMTP_APP_PASSWORD", "").strip()
    to_email = os.environ.get("ALERT_TO_EMAIL", smtp_email).strip()
    if not to_email:
        return False

    top = alerts[0]
    subject = f"[OPS TICKET {top['severity']}] {top['code']}: {top['title']}"
    row_parts = []
    for a in alerts:
        url = a.get("url")
        link_html = f'<a href="{url}" style="color:#38bdf8;">View Ticket</a>' if url else "Logged"
        row_parts.append(
            f"<tr>"
            f"<td style='padding:8px;border-bottom:1px solid #1e293b;'><b>{a['code']}</b> ({a['severity']})</td>"
            f"<td style='padding:8px;border-bottom:1px solid #1e293b;'>{a['title']}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #1e293b;'>{a['summary']}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #1e293b;'>{link_html}</td>"
            f"</tr>"
        )
    rows = "".join(row_parts)
    html = f"""
    <div style="font-family:Inter,Arial,sans-serif;background:#0b1120;color:#e2e8f0;padding:24px;border-radius:12px;">
      <h2 style="margin:0 0 8px 0;color:#fbbf24;">Alpha-Screener Quant Ops Ticket Alert ({now_hkt.strftime('%Y-%m-%d %H:%M HKT')})</h2>
      <p style="margin:0 0 14px 0;color:#94a3b8;font-size:13px;">Automated monitoring detected an abnormality and logged an IT/Quant ticket.</p>
      <table style="width:100%;border-collapse:collapse;background:#111827;font-size:13px;">
        <thead><tr style="text-align:left;color:#94a3b8;background:#0f172a;">
          <th style="padding:8px;">Code</th><th style="padding:8px;">Incident</th>
          <th style="padding:8px;">Details</th><th style="padding:8px;">Ticket</th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """
    if resend_key:
        try:
            body = {"from": "Alpha Screener Ops <onboarding@resend.dev>", "to": [to_email], "subject": subject, "html": html}
            req = urllib.request.Request(
                "https://api.resend.com/emails",
                data=json.dumps(body).encode("utf-8"),
                headers={"Authorization": f"Bearer {resend_key}", "Content-Type": "application/json", "User-Agent": "AlphaScreener/1.0"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=15)
            print(f"[OPS EMAIL] Sent via Resend -> {to_email}")
            return True
        except Exception as exc:
            print(f"[OPS RESEND ERROR] {exc}")

    if smtp_email and smtp_pass:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = smtp_email
            msg["To"] = to_email
            msg.attach(MIMEText(html, "html", "utf-8"))
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(smtp_email, "".join(smtp_pass.split()))
                server.sendmail(smtp_email, [to_email], msg.as_string())
            print(f"[OPS EMAIL] Sent via Gmail -> {to_email}")
            return True
        except Exception as exc:
            print(f"[OPS SMTP ERROR] {exc}")
    return False


# =============================================================================
# TELEMETRY LEDGER UPDATE
# =============================================================================
def record_scan_telemetry(payload: Dict[str, Any], now_hkt: datetime) -> List[Dict[str, Any]]:
    ledger: List[Dict[str, Any]] = load_json(TELEMETRY_PATH, [])
    today_str = now_hkt.strftime("%Y-%m-%d")

    active_regions = payload.get("active_regions", [])
    signals = payload.get("signals", [])
    buy_sigs = [s for s in signals if s.get("strategy") in VALID_BUY_STRATS]
    high_conv = [s for s in buy_sigs if float(s.get("conviction", 0)) >= 8.0]
    sell_sigs = [s for s in signals if s.get("strategy") == "SELL Warning"]
    radar_sigs = [s for s in signals if s.get("strategy") == "Watch Radar"]

    expected = int(payload.get("scanned_count", 0) or 0)
    fetched = int(payload.get("fetched_count", expected) or 0)
    fetch_ratio = round(fetched / max(1, expected), 3) if expected > 0 else 1.0

    mr = payload.get("market_regime", {})
    lead = payload.get("leading_indicators", {})

    rec = next((r for r in ledger if r.get("date") == today_str), None)
    if rec is None:
        rec = {
            "date": today_str,
            "scans_total": 0,
            "hk_scans": 0,
            "us_scans": 0,
            "last_scan_hkt": "",
            "last_scan_iso": "",
            "last_fetched": fetched,
            "last_expected": expected,
            "min_fetch_ratio": fetch_ratio,
            "peak_buy_signals": 0,
            "unique_buy_tickers": [],
            "peak_high_conv": 0,
            "peak_sell_warnings": 0,
            "peak_watch_radar": 0,
            "us_regime": mr.get("US", "NEUTRAL"),
            "hk_regime": mr.get("HK", "NEUTRAL"),
            "vix": float(mr.get("vix", 20.0) or 20.0),
            "leading_level": lead.get("level", "CALM"),
        }
        ledger.append(rec)

    rec["scans_total"] = int(rec.get("scans_total", 0)) + 1
    if "HK" in active_regions:
        rec["hk_scans"] = int(rec.get("hk_scans", 0)) + 1
    if "US" in active_regions:
        rec["us_scans"] = int(rec.get("us_scans", 0)) + 1
    rec["last_scan_hkt"] = payload.get("updated_at_hkt", now_hkt.strftime("%Y-%m-%d %H:%M HKT"))
    rec["last_scan_iso"] = now_hkt.isoformat()
    rec["last_fetched"] = fetched
    rec["last_expected"] = expected
    rec["min_fetch_ratio"] = min(float(rec.get("min_fetch_ratio", 1.0)), fetch_ratio)
    rec["peak_buy_signals"] = max(int(rec.get("peak_buy_signals", 0)), len(buy_sigs))
    uniq = sorted(set(rec.get("unique_buy_tickers", [])) | {s["ticker"] for s in buy_sigs})
    rec["unique_buy_tickers"] = uniq
    rec["peak_high_conv"] = max(int(rec.get("peak_high_conv", 0)), len(high_conv))
    rec["peak_sell_warnings"] = max(int(rec.get("peak_sell_warnings", 0)), len(sell_sigs))
    rec["peak_watch_radar"] = max(int(rec.get("peak_watch_radar", 0)), len(radar_sigs))
    rec["us_regime"] = mr.get("US", rec.get("us_regime", "NEUTRAL"))
    rec["hk_regime"] = mr.get("HK", rec.get("hk_regime", "NEUTRAL"))
    rec["vix"] = float(mr.get("vix", rec.get("vix", 20.0)) or 20.0)
    rec["leading_level"] = lead.get("level", rec.get("leading_level", "CALM"))

    ledger = sorted(ledger, key=lambda x: x["date"])[-90:]
    save_json(TELEMETRY_PATH, ledger)
    return ledger


# =============================================================================
# ANOMALY DETECTION ENGINE
# =============================================================================
def evaluate_anomalies(
    mode: str,
    ledger: List[Dict[str, Any]],
    payload: Dict[str, Any],
    audit_log: List[Dict[str, Any]],
    now_hkt: datetime,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Return (active_incidents, resolved_codes)."""
    incidents: List[Dict[str, Any]] = []
    resolved: List[str] = []

    today_str = now_hkt.strftime("%Y-%m-%d")
    yest_str = (now_hkt - timedelta(days=1)).strftime("%Y-%m-%d")
    today_rec = next((r for r in ledger if r.get("date") == today_str), None)
    yest_rec = next((r for r in ledger if r.get("date") == yest_str), None)

    # 1. OPS-DOWN (Uptime / Missed Session Check — primarily in watchdog mode)
    ops_down_reasons: List[str] = []
    if mode == "watchdog":
        wd = now_hkt.weekday()  # 0=Mon..4=Fri, 5=Sat, 6=Sun
        hm = now_hkt.hour * 60 + now_hkt.minute
        # Post-HK close check (Mon-Fri 16:15-20:00 HKT)
        if wd < 5 and (16 * 60 + 15 <= hm <= 20 * 60):
            if not today_rec or int(today_rec.get("hk_scans", 0)) == 0:
                ops_down_reasons.append(f"0 HKEX scans recorded on {today_str} by {now_hkt.strftime('%H:%M HKT')} (possible cron/GitHub Actions outage or HK holiday).")
        # Post-US close check (Tue-Sat 05:15-09:00 HKT)
        if 1 <= wd <= 5 and (5 * 60 + 15 <= hm <= 9 * 60):
            us_today = int(today_rec.get("us_scans", 0)) if today_rec else 0
            us_yest = int(yest_rec.get("us_scans", 0)) if yest_rec else 0
            if (us_today + us_yest) == 0:
                ops_down_reasons.append(f"0 US session scans recorded for overnight session ending {today_str} {now_hkt.strftime('%H:%M HKT')}.")
    else:
        # Clean scan just finished -> OPS-DOWN & SCAN-CRASH are resolved!
        resolved.append("OPS-DOWN")
        resolved.append("SCAN-CRASH")

    if ops_down_reasons:
        incidents.append({
            "code": "OPS-DOWN",
            "severity": "P1",
            "title": "Screener missed scheduled market session",
            "summary": " ".join(ops_down_reasons),
            "body": (
                f"### Automated Incident Report (`OPS-DOWN`)\n"
                f"- **Detected at:** `{now_hkt.strftime('%Y-%m-%d %H:%M HKT')}`\n"
                f"- **Details:** {' '.join(ops_down_reasons)}\n"
                f"- **Last recorded scan:** `{payload.get('updated_at_hkt', 'unknown')}`\n\n"
                f"#### Suggested Troubleshooting\n"
                f"1. Check `cron-job.org` execution history for HTTP errors (token expiry / 401 / 429).\n"
                f"2. Check GitHub Actions `scan.yml` logs for runtime failures.\n"
                f"3. Confirm whether today was a public market holiday."
            ),
        })

    # 2. DATA-OUTAGE (Yahoo Finance download collapse or missing benchmark)
    expected = int(payload.get("scanned_count", 0) or 0)
    fetched = int(payload.get("fetched_count", expected) or 0)
    fetch_ratio = (fetched / expected) if expected > 0 else 1.0
    mr = payload.get("market_regime", {})
    if expected > 10 and (fetch_ratio < 0.80 or mr.get("US") == "NEUTRAL" and float(mr.get("vix", 0)) == 20.0 and fetched == 0):
        incidents.append({
            "code": "DATA-OUTAGE",
            "severity": "P1",
            "title": f"Market data outage ({fetched}/{expected} tickers loaded)",
            "summary": f"Only {fetched}/{expected} ({fetch_ratio*100:.0f}%) tickers loaded from Yahoo Finance.",
            "body": (
                f"### Automated Incident Report (`DATA-OUTAGE`)\n"
                f"- **Detected at:** `{now_hkt.strftime('%Y-%m-%d %H:%M HKT')}`\n"
                f"- **Tickers Fetched:** `{fetched} / {expected}` (`{fetch_ratio*100:.1f}%`)\n"
                f"- **Market Regime Payload:** `{json.dumps(mr)}`\n\n"
                f"#### Suggested Troubleshooting\n"
                f"1. Check Yahoo Finance rate limiting or `yfinance` upgrade needed in `requirements.txt`.\n"
                f"2. Re-run `scan.yml` via workflow_dispatch."
            ),
        })
    elif expected > 10 and fetch_ratio >= 0.85:
        resolved.append("DATA-OUTAGE")

    # 3. SIG-FLOOD (Too Noisy — sudden signal explosion)
    if today_rec:
        n_buy = int(today_rec.get("peak_buy_signals", 0))
        vix_now = float(today_rec.get("vix", 20.0))
        prev_14 = [int(r.get("peak_buy_signals", 0)) for r in ledger[-15:-1] if int(r.get("scans_total", 0)) > 0]
        med_14 = float(statistics.median(prev_14)) if len(prev_14) >= 5 else 6.0
        is_panic_bounce = vix_now >= 28.0
        if (not is_panic_bounce) and (n_buy >= 18 or (len(prev_14) >= 5 and n_buy >= 10 and n_buy > max(3.0, med_14 * 3.0))):
            incidents.append({
                "code": "SIG-FLOOD",
                "severity": "P2",
                "title": f"Signal noise spike ({n_buy} buys vs 14D median {med_14:.1f})",
                "summary": f"{n_buy} buy signals today (14D median {med_14:.1f}, VIX {vix_now:.1f}). Filters may be too loose.",
                "body": (
                    f"### Automated Abnormality Report (`SIG-FLOOD`)\n"
                    f"- **Date:** `{today_str}` | **Peak Buy Signals:** `{n_buy}` (14D median: `{med_14:.1f}`)\n"
                    f"- **Regime:** US `{today_rec.get('us_regime')}` / HK `{today_rec.get('hk_regime')}` | **VIX:** `{vix_now:.2f}`\n"
                    f"- **Unique Tickers:** `{', '.join(today_rec.get('unique_buy_tickers', [])[:20])}`\n\n"
                    f"#### Action Needed\n"
                    f"Inspect whether entry thresholds or ML conviction calibration loosened too much in current volatility."
                ),
            })

    # 4. SIG-DROUGHT (Too Strict — 5 straight BULL days with 0 high-conv signals, OR 4 non-bear days with 0 buys)
    trading_days = [r for r in ledger if int(r.get("scans_total", 0)) > 0]
    if len(trading_days) >= 5:
        last5 = trading_days[-5:]
        all_bull = all(
            (r.get("us_regime") in ("BULL", "STRONG BULL") or r.get("hk_regime") in ("BULL", "STRONG BULL"))
            and r.get("leading_level") == "CALM"
            for r in last5
        )
        zero_hi_conv = all(int(r.get("peak_high_conv", 0)) == 0 for r in last5)
        if all_bull and zero_hi_conv:
            incidents.append({
                "code": "SIG-DROUGHT",
                "severity": "P2",
                "title": "Signal drought: 0 high-conviction (>=8.0) buys across 5 BULL days",
                "summary": "5 consecutive calm BULL days produced 0 >=8.0 setups. Filters or ML threshold may be too strict.",
                "body": (
                    f"### Automated Abnormality Report (`SIG-DROUGHT`)\n"
                    f"- **Window:** `{last5[0]['date']}` -> `{last5[-1]['date']}` (5 consecutive calm BULL days)\n"
                    f"- **Daily Peak Buys:** `{[r.get('peak_buy_signals', 0) for r in last5]}` | **>=8.0 Buys:** `[0, 0, 0, 0, 0]`\n\n"
                    f"#### Action Needed\n"
                    f"Check `data/ml_model.json` strategy penalties / auto-throttling and verify whether entry gates are choking signals."
                ),
            })

    # 5. ML-DRIFT (Weekly ML retrain rejected 2x consecutively OR core strategy throttled)
    if audit_log:
        latest = audit_log[-1]
        drift_notes: List[str] = []
        if len(audit_log) >= 2 and (not audit_log[-1].get("promoted")) and (not audit_log[-2].get("promoted")):
            drift_notes.append(f"Weekly ML Challenger failed 4-Gate promotion 2 weeks in a row (`{latest.get('gate_notes')}`).")
        sh = latest.get("strategy_health_12m", {})
        for cs in CORE_STRATEGIES:
            st = sh.get(cs, {})
            if st.get("status") == "THROTTLED":
                drift_notes.append(f"Core strategy **{cs}** auto-throttled (12M PF `{st.get('pf_12m')}` < 1.05 over `{st.get('trades_12m')}` trades).")
        if drift_notes:
            incidents.append({
                "code": "ML-DRIFT",
                "severity": "P3",
                "title": "ML model drift or core strategy degradation detected",
                "summary": " ".join(drift_notes),
                "body": (
                    f"### Automated Quant Ops Report (`ML-DRIFT`)\n"
                    f"- **Latest Retrain:** `{latest.get('run_at_hkt')}`\n"
                    f"- **Findings:**\n" + "\n".join(f"  - {n}" for n in drift_notes) + "\n"
                    f"- **Live Signal Stats:** `{json.dumps(latest.get('live_stats', {}))}`\n\n"
                    f"#### Action Needed\n"
                    f"Review `data/ml_audit_log.json` and run a fresh multi-regime diagnostic to evolve parameters."
                ),
            })

    return incidents, resolved


def handle_rsi_evolution_report(audit_log: List[Dict[str, Any]], open_issues: List[Dict[str, Any]], dry_run: bool, now_hkt: datetime) -> None:
    """Create an [RSI-EVOLUTION] GitHub Issue whenever Sunday's RSI tournament promotes a new generation."""
    if not audit_log:
        return
    latest = audit_log[-1]
    ch = latest.get("challenger", {})
    prev = latest.get("champion_prev") or {}
    promoted = bool(latest.get("promoted"))
    gen_changed = ch.get("generation") and (ch.get("generation") != prev.get("generation"))
    pf_jump = float(ch.get("oos_top_pf", 0)) - float(prev.get("oos_top_pf", 0))

    if promoted and (gen_changed or pf_jump >= 0.04):
        title = f"Auto-Promoted {ch.get('generation', 'ML')} (Top PF {prev.get('oos_top_pf', 0):.2f} -> {ch.get('oos_top_pf', 0):.2f})"
        body = (
            f"### Weekly Recursive Self-Improvement (`RSI-EVOLUTION`) Report\n"
            f"- **Run Time:** `{latest.get('run_at_hkt')}`\n"
            f"- **Winning Generation:** `{ch.get('generation', 'gen1')}` (`C={ch.get('c')}`, `RW={ch.get('recency_weight')}`, `penalty={ch.get('penalty', 'l2')}`)\n"
            f"- **OOS Performance:** PF `{ch.get('oos_pf')}` | Top >=8.0 PF `{ch.get('oos_top_pf')}` (`{ch.get('oos_top_trades')}` tr) | AUC `{ch.get('oos_auc')}`\n"
            f"- **Previous Champion:** `{prev.get('generation', 'gen1')}` (Top PF `{prev.get('oos_top_pf', '--')}`, AUC `{prev.get('oos_auc', '--')}`)\n"
            f"- **Top Learned Positive Drivers:** `{', '.join(latest.get('top_positive_features', []))}`\n"
            f"- **Pruned / Weak Features:** `{latest.get('pruned_feature_count', 0)}`\n"
            f"- **Live Graded Signals:** `{json.dumps(latest.get('live_stats', {}))}`\n"
            f"- **12M Strategy Health:** `{json.dumps(latest.get('strategy_health_12m', {}))}`"
        )
        open_or_update_ticket("RSI-EVOLUTION", "P3", title, body, open_issues, dry_run, now_hkt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha-Screener Quant Ops Watchdog & Auto-Ticketing")
    parser.add_argument("--mode", choices=["scan", "watchdog", "rsi-report", "crash-alert"], default="scan")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate anomalies without creating GitHub Issues or sending emails")
    args = parser.parse_args()

    now_hkt = datetime.now(HKT)
    payload = load_json(SIGNALS_PATH, {})
    audit_log = load_json(AUDIT_LOG_PATH, [])
    ops_state = load_json(OPS_STATE_PATH, {})

    if args.mode == "crash-alert":
        # Dedicated 1-email-per-outage crash handler invoked via `if: failure()` in scan.yml
        open_issues = [] if args.dry_run else list_open_ops_issues()
        run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
        repo = os.environ.get("GITHUB_REPOSITORY", "trumanlau/Alpha-Screener").strip()
        run_url = f"https://github.com/{repo}/actions/runs/{run_id}" if run_id else f"https://github.com/{repo}/actions"
        body = (
            f"### Automated Crash Alert (`SCAN-CRASH`)\n"
            f"- **Detected at:** `{now_hkt.strftime('%Y-%m-%d %H:%M HKT')}`\n"
            f"- **Failed Workflow Run:** {run_url}\n"
            f"- **Last Healthy Scan:** `{payload.get('updated_at_hkt', 'unknown')}`\n\n"
            f"#### Spam-Free Policy\n"
            f"Only **1 email** is sent while this issue stays open. Once `scan.yml` passes again, this ticket will auto-close."
        )
        url, is_new = open_or_update_ticket(
            "SCAN-CRASH",
            "P1",
            "Intraday scanner workflow crashed",
            body,
            open_issues,
            args.dry_run,
            now_hkt,
        )
        if is_new:
            inc = {
                "code": "SCAN-CRASH",
                "severity": "P1",
                "title": "Intraday scanner workflow crashed",
                "summary": f"scan.yml failed at {now_hkt.strftime('%H:%M HKT')}. Only 1 alert email sent until recovery.",
                "url": url or run_url,
            }
            send_ops_email([inc], now_hkt, args.dry_run)
        print(f"[OPS CRASH-ALERT] {now_hkt.strftime('%H:%M HKT')} | is_new={is_new} | ticket={url}")
        return

    if args.mode == "scan" and payload:
        ledger = record_scan_telemetry(payload, now_hkt)
    else:
        ledger = load_json(TELEMETRY_PATH, [])

    open_issues = [] if args.dry_run else list_open_ops_issues()

    if args.mode == "rsi-report":
        handle_rsi_evolution_report(audit_log, open_issues, args.dry_run, now_hkt)

    incidents, resolved_codes = evaluate_anomalies(args.mode, ledger, payload, audit_log, now_hkt)

    # Auto-close recovered P1 tickets
    for rcode in resolved_codes:
        auto_close_ticket(rcode, f"Clean {args.mode} check passed.", open_issues, args.dry_run, now_hkt)

    # Open/update tickets & send deduplicated emails (max 1 email per 24h per ticket code)
    to_email: List[Dict[str, Any]] = []
    for inc in incidents:
        url, is_new = open_or_update_ticket(
            inc["code"], inc["severity"], inc["title"], inc["body"], open_issues, args.dry_run, now_hkt
        )
        inc["url"] = url
        last_em = ops_state.get(f"email:{inc['code']}")
        can_email = True
        if last_em:
            try:
                if now_hkt - datetime.fromisoformat(last_em) < timedelta(hours=24):
                    can_email = False
            except Exception:
                pass
        if can_email and (is_new or inc["severity"] == "P1"):
            to_email.append(inc)

    if to_email and send_ops_email(to_email, now_hkt, args.dry_run):
        for inc in to_email:
            ops_state[f"email:{inc['code']}"] = now_hkt.isoformat()
        save_json(OPS_STATE_PATH, ops_state)

    # Embed compact ops_health status inside data/signals.json for the live dashboard badge
    if payload and not args.dry_run:
        active_codes = [inc["code"] for inc in incidents]
        worst = "CRITICAL" if any(i["severity"] == "P1" for i in incidents) else ("WARN" if incidents else "OK")
        payload["ops_health"] = {
            "status": worst,
            "active_tickets": active_codes,
            "ticket_count": len(active_codes),
            "checked_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
            "issues_url": "https://github.com/trumanlau/Alpha-Screener/issues?q=is%3Aissue+is%3Aopen+label%3Aops-ticket",
        }
        save_json(SIGNALS_PATH, payload)

    print(
        f"[OPS {args.mode.upper()}] {now_hkt.strftime('%H:%M HKT')} | "
        f"Days logged: {len(ledger)} | Active incidents: {[i['code'] for i in incidents]} | Resolved: {resolved_codes}"
    )


if __name__ == "__main__":
    main()
