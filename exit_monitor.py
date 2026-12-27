#!/usr/bin/env python3
"""
Monitors active holdings in positions.json and sends SELL / EXIT alerts via Resend.
Supports Option C exit styles:
  - HYBRID_EMA5 (Oversold Reversal / RS Pullback): 5-EMA snapback trim 60% -> BE + 10-EMA / T2 runner
  - TRAIL_E20   (BB Squeeze / 20D Trend): Wide 20-EMA daily trend trail
  - BEAR        (HK Bear CBBC Fade): Stop above entry, take-profit below 5-EMA / T1
"""

import json
import os
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

import alert_dedupe

HKT = pytz.timezone("Asia/Hong_Kong")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def compute_rsi2(series: pd.Series) -> float:
    if len(series) < 4:
        return 50.0
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    val = float((100.0 - (100.0 / (1.0 + rs))).iloc[-1])
    return 50.0 if np.isnan(val) else round(val, 1)


def send_exit_email(alerts: list, now_hkt: datetime) -> bool:
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    to_email = os.environ.get("ALERT_TO_EMAIL", os.environ.get("SMTP_EMAIL", "")).strip()
    if not resend_key or not to_email:
        print("[EXIT MONITOR] Missing RESEND_API_KEY or ALERT_TO_EMAIL.")
        return False

    top = alerts[0]
    subj = f"[{top['action']}] {top['ticker']} @ {top['sym']}{top['price']:.2f} ({top['pnl_pct']:+.2f}%)"
    rows = "".join(
        f"<tr>"
        f"<td style='padding:8px;border-bottom:1px solid #334155;'><b>{a['ticker']}</b></td>"
        f"<td style='padding:8px;border-bottom:1px solid #334155;color:{a['color']};font-weight:bold;'>{a['action']}</td>"
        f"<td style='padding:8px;border-bottom:1px solid #334155;'>{a['sym']}{a['price']:.2f} ({a['pnl_pct']:+.2f}%)</td>"
        f"<td style='padding:8px;border-bottom:1px solid #334155;'>{a['reason']}</td>"
        f"</tr>"
        for a in alerts
    )
    html = (
        f"<div style='font-family:Arial,sans-serif;background:#0b1120;color:#e2e8f0;padding:20px;border-radius:10px;'>"
        f"<h2 style='margin:0 0 8px 0;color:#fff;'>SELL / EXIT ALERT ({now_hkt.strftime('%H:%M HKT')})</h2>"
        f"<table style='width:100%;border-collapse:collapse;font-size:13px;'>"
        f"<thead><tr style='text-align:left;color:#94a3b8;'>"
        f"<th style='padding:8px;'>Ticker</th><th style='padding:8px;'>Action</th>"
        f"<th style='padding:8px;'>Live Price</th><th style='padding:8px;'>Trigger</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        f"<p style='margin-top:14px;'><a href='https://trumanlau.github.io/Alpha-Screener/' style='color:#34d399;'>Open Live Dashboard &rarr;</a></p>"
        f"</div>"
    )
    body = {
        "from": "Alpha Screener <onboarding@resend.dev>",
        "to": [to_email],
        "subject": subj,
        "html": html,
    }
    try:
        req = urllib.request.Request(
            "https://api.resend.com/emails",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {resend_key}",
                "Content-Type": "application/json",
                "User-Agent": "AlphaScreener/1.0",
            },
            method="POST",
        )
        urllib.request.urlopen(req, timeout=20)
        print(f"[EXIT EMAIL] Sent for {[a['ticker'] for a in alerts]} -> {to_email}")
        return True
    except Exception as exc:
        print(f"[EXIT EMAIL ERROR] {exc}")
        return False


def main() -> None:
    now_hkt = datetime.now(HKT)
    positions = [p for p in load_json(ROOT / "positions.json", []) if p.get("active")]
    if not positions:
        print("[EXIT MONITOR] No active positions in positions.json.")
        return

    # Episode-based email de-duplication (alert_dedupe.py), sharing the
    # state file with scanner.py: a ticker:action alert is emailed only
    # the first time it triggers, and resets once the condition clears.
    dedupe_path = DATA_DIR / "email_alert_state.json"
    dedupe_state = load_json(dedupe_path, None)
    if not isinstance(dedupe_state, dict):
        dedupe_state = alert_dedupe.empty_state()
    triggered = []

    for pos in positions:
        tk = pos["ticker"]
        try:
            df = yf.download(tk, period="3mo", interval="1d", progress=False)
            df_15m = yf.download(tk, period="2d", interval="15m", progress=False)
            if df_15m.empty or df.empty:
                continue
            close_col = df_15m["Close"].squeeze()
            daily_close = df["Close"].squeeze()
            price = float(close_col.iloc[-1])
            ema5 = float(daily_close.ewm(span=5, adjust=False).mean().iloc[-1])
            ema10 = float(daily_close.ewm(span=10, adjust=False).mean().iloc[-1])
            ema20 = float(daily_close.ewm(span=20, adjust=False).mean().iloc[-1])
            rsi2 = compute_rsi2(daily_close)
        except Exception as exc:
            print(f"[EXIT MONITOR] Skip {tk}: {exc}")
            continue

        entry = float(pos["entry_price"])
        sl = float(pos["stop_loss"])
        t1 = float(pos["target1"])
        direction = str(pos.get("direction", "LONG")).upper()
        strategy = str(pos.get("strategy", ""))
        exit_style = str(pos.get("exit_style", "")).upper()
        if not exit_style:
            if direction == "BEAR" or strategy == "HK Bear CBBC":
                exit_style = "BEAR"
            elif strategy in ("BB Squeeze", "20D Trend") or pos.get("trail_20ema"):
                exit_style = "TRAIL_E20"
            elif strategy in ("Oversold Reversal", "RS Pullback") or pos.get("snapback_5ema"):
                exit_style = "HYBRID_EMA5"
            else:
                exit_style = "STANDARD"

        t2_default = t1 * 0.94 if direction == "BEAR" else t1 * 1.1
        t2 = float(pos.get("target2", t2_default))
        pnl_pct = (((entry - price) / entry) if direction == "BEAR" else ((price - entry) / entry)) * 100.0
        sym = "$" if pos.get("currency", "HKD") == "USD" else "HK$"

        action = reason = color = None

        if exit_style == "BEAR":
            if price >= sl:
                action, color = "BEAR STOP-LOSS EXIT", "#f43f5e"
                reason = f"Underlying rose above {sym}{sl:.2f} — exit Bear CBBC to protect capital"
            elif price <= t2:
                action, color = "BEAR TAKE-PROFIT T2", "#10b981"
                reason = f"Underlying hit T2 {sym}{t2:.2f} — lock in Bear CBBC gains"
            elif price <= ema5 or rsi2 < 30.0 or price <= t1:
                action, color = "BEAR 5-EMA PROFIT EXIT", "#34d399"
                reason = f"Underlying dropped below 5-EMA ({sym}{ema5:.2f}) / RSI2 {rsi2:.0f} — exit Bear CBBC"

        elif exit_style == "TRAIL_E20":
            if price <= sl:
                action, color = "STOP-LOSS EXIT", "#f43f5e"
                reason = f"Hit wide trend stop {sym}{sl:.2f} — exit to protect capital"
            elif price < ema20:
                action, color = "20-EMA TREND TRAIL EXIT", "#f59e0b"
                reason = f"Price below 20-EMA ({sym}{ema20:.2f}) — exit trend position"
            elif price >= t2:
                action, color = "TAKE-PROFIT T2 MILESTONE", "#10b981"
                reason = f"Reached T2 {sym}{t2:.2f} — consider trimming or tightening 20-EMA trail"

        elif exit_style == "HYBRID_EMA5":
            if price <= sl:
                action, color = "STOP-LOSS EXIT", "#f43f5e"
                reason = f"Hit stop-loss {sym}{sl:.2f} — exit to protect capital"
            elif price >= t2:
                action, color = "TAKE-PROFIT T2", "#10b981"
                reason = f"Hit T2 {sym}{t2:.2f} — close remaining runner"
            elif (price > ema5 or rsi2 > 70.0) and pnl_pct > 0.5:
                action, color = "5-EMA SNAPBACK TRIM 60%", "#34d399"
                reason = f"Snapped above 5-EMA ({sym}{ema5:.2f}) / RSI2 {rsi2:.0f} — trim 60% & move stop to breakeven ({sym}{entry:.2f})"
            elif pos.get("trail_10ema") and pnl_pct > 1.5 and price < ema10:
                action, color = "10-EMA RUNNER EXIT", "#f59e0b"
                reason = f"Closed below 10-EMA ({sym}{ema10:.2f}) while in profit — exit remaining 40% runner"

        else:
            if price <= sl:
                action, color = "STOP-LOSS EXIT", "#f43f5e"
                reason = f"Hit stop-loss {sym}{sl:.2f} — exit to protect capital"
            elif price >= t2:
                action, color = "TAKE-PROFIT T2", "#10b981"
                reason = f"Hit T2 {sym}{t2:.2f} — lock in gains or tighten trail"
            elif price >= t1:
                action, color = "TAKE-PROFIT T1", "#34d399"
                reason = f"Hit T1 {sym}{t1:.2f} — trim 50% & move stop to breakeven ({sym}{entry:.2f})"
            elif pos.get("trail_10ema") and pnl_pct > 2.0 and price < ema10:
                action, color = "10-EMA TRAIL EXIT", "#f59e0b"
                reason = f"Closed below 10-EMA ({sym}{ema10:.2f}) while in profit — consider trailing out"

        if not action:
            continue

        triggered.append({
            "ticker": tk, "action": action, "color": color,
            "price": price, "pnl_pct": pnl_pct, "sym": sym, "reason": reason,
            "stop": sl, "target": t1,
        })

    # Episode filter: only keys that were not already active last run are
    # emailed (and mirrored to the dashboard). The new exit state is the
    # current key set, committed on a successful send — or immediately
    # when there is nothing to send, so episode resets still persist. A
    # failed send keeps the old state and retries next run.
    current_keys = [f"{a['ticker']}:{a['action']}" for a in triggered]
    send_keys, new_exit = alert_dedupe.plan_exit_alerts(dedupe_state, current_keys)
    send_set = set(send_keys)
    to_email = [a for a in triggered if f"{a['ticker']}:{a['action']}" in send_set]

    if to_email:
        # Sync personal SELL/EXIT alerts to data/signals.json so dashboard Alerts drawer shows them too
        sig_path = DATA_DIR / "signals.json"
        sig_payload = load_json(sig_path, {})
        if isinstance(sig_payload, dict) and "recent_alerts" in sig_payload:
            new_dash_alerts = [
                {
                    "id": f"exit-{a['ticker']}-{now_hkt.strftime('%H%M')}",
                    "time": now_hkt.strftime("%H:%M HKT"),
                    "ticker": a["ticker"],
                    "strategy": "SELL Warning",
                    "conviction": 9.5,
                    "price": f"{a['sym']}{a['price']:.2f} ({a['pnl_pct']:+.1f}%)",
                    "stop": f"{a['sym']}{a['stop']:.2f}",
                    "target": f"{a['action']}",
                    "channel": "Exit Monitor + Email",
                    "unread": True,
                }
                for a in to_email
            ]
            sig_payload["recent_alerts"] = (new_dash_alerts + sig_payload.get("recent_alerts", []))[:14]
            sig_path.write_text(json.dumps(sig_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if send_exit_email(to_email, now_hkt):
            dedupe_state["exit"] = new_exit
            dedupe_path.write_text(json.dumps(dedupe_state, indent=2), encoding="utf-8")
    elif new_exit != (dedupe_state.get("exit") or []):
        dedupe_state["exit"] = new_exit
        dedupe_path.write_text(json.dumps(dedupe_state, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
