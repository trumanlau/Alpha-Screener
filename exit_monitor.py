#!/usr/bin/env python3
"""Monitors active holdings in positions.json and sends SELL / EXIT alerts via Resend."""

import json
import os
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pytz
import yfinance as yf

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

    hist_path = DATA_DIR / "exit_alert_history.json"
    history = load_json(hist_path, {})
    cooldown = timedelta(minutes=60)
    triggered = []

    for pos in positions:
        tk = pos["ticker"]
        try:
            df = yf.download(tk, period="1mo", interval="1d", progress=False)
            df_15m = yf.download(tk, period="2d", interval="15m", progress=False)
            if df_15m.empty or df.empty:
                continue
            close_col = df_15m["Close"].squeeze()
            daily_close = df["Close"].squeeze()
            price = float(close_col.iloc[-1])
            ema10 = float(daily_close.ewm(span=10, adjust=False).mean().iloc[-1])
        except Exception as exc:
            print(f"[EXIT MONITOR] Skip {tk}: {exc}")
            continue

        entry = float(pos["entry_price"])
        sl = float(pos["stop_loss"])
        t1 = float(pos["target1"])
        t2 = float(pos.get("target2", t1 * 1.1))
        pnl_pct = ((price - entry) / entry) * 100.0
        sym = "$" if pos.get("currency", "HKD") == "USD" else "HK$"

        action = reason = color = None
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

        key = f"{tk}:{action}"
        last_iso = history.get(key)
        if last_iso:
            try:
                if now_hkt - datetime.fromisoformat(last_iso) < cooldown:
                    continue
            except Exception:
                pass

        triggered.append({
            "ticker": tk, "action": action, "color": color,
            "price": price, "pnl_pct": pnl_pct, "sym": sym, "reason": reason,
        })

    if triggered and send_exit_email(triggered, now_hkt):
        for a in triggered:
            history[f"{a['ticker']}:{a['action']}"] = now_hkt.isoformat()
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
