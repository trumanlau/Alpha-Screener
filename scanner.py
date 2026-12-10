#!/usr/bin/env python3
"""
HK & US Alpha Screener — Live Intraday Pattern Scanner & Email Alert Engine
Designed for the 2-Month Absolute Return Competition (Rule 3.1 Compliant).

Usage:
  python scanner.py                  # Auto-detects active HK or US regular session
  python scanner.py --force ALL      # Force scan both HK & US (for testing anytime)
  python scanner.py --force HK       # Force scan HKEX only
  python scanner.py --force US       # Force scan US only
  python scanner.py --loop           # Run continuously every 15 minutes locally
"""

import argparse
import json
import os
import smtplib
import time
import urllib.request
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

HKT = pytz.timezone("Asia/Hong_Kong")
US_EAST = pytz.timezone("America/New_York")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_active_regions(now_hkt: datetime) -> List[str]:
    """Return active regular-session markets based on real HK and NY wall-clock hours."""
    regions: List[str] = []

    # HKEX Regular Hours: Mon-Fri 09:30-12:05 and 13:00-16:05 HKT
    if now_hkt.weekday() < 5:
        hm = now_hkt.hour * 60 + now_hkt.minute
        if (9 * 60 + 30 <= hm <= 12 * 60 + 5) or (13 * 60 <= hm <= 16 * 60 + 5):
            regions.append("HK")

    # US Regular Hours: Mon-Fri 09:30-16:05 America/New_York (handles DST automatically)
    now_ny = now_hkt.astimezone(US_EAST)
    if now_ny.weekday() < 5:
        ny_hm = now_ny.hour * 60 + now_ny.minute
        if 9 * 60 + 30 <= ny_hm <= 16 * 60 + 5:
            regions.append("US")

    return regions


def compute_rsi(series: pd.Series, period: int = 14) -> float:
    if len(series) < period + 2:
        return 50.0
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = float(rsi.iloc[-1])
    return 50.0 if np.isnan(val) else round(val, 1)


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 1:
        return float((df["High"] - df["Low"]).mean())
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    val = float(tr.rolling(period).mean().iloc[-1])
    return val if not np.isnan(val) and val > 0 else float(df["Close"].iloc[-1] * 0.025)


def extract_ticker_df(raw: pd.DataFrame, ticker: str, single: bool) -> Optional[pd.DataFrame]:
    try:
        df = raw.copy() if single else raw[ticker].copy()
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if df.empty or len(df) < 12:
            return None
        return df
    except Exception:
        return None


def analyze_ticker(
    item: Dict[str, Any],
    df_15m: pd.DataFrame,
    df_1d: pd.DataFrame,
    now_hkt: datetime,
) -> Optional[Dict[str, Any]]:
    """Run VCP Breakout, 15m ORB, Trend Pullback, and HK CBBC Amplifier detectors."""
    close_15m = df_15m["Close"]
    vol_15m = df_15m["Volume"].fillna(0)
    price = float(close_15m.iloc[-1])
    if price <= 0:
        return None

    # Daily context
    daily_close = df_1d["Close"]
    prev_day_close = float(daily_close.iloc[-2]) if len(daily_close) >= 2 else float(close_15m.iloc[0])
    change_pct = ((price - prev_day_close) / prev_day_close) * 100.0 if prev_day_close > 0 else 0.0

    ema10_d = float(daily_close.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20_d = float(daily_close.ewm(span=20, adjust=False).mean().iloc[-1])
    sma50_d = float(daily_close.rolling(min(50, len(daily_close))).mean().iloc[-1])
    high_20d = float(df_1d["High"].tail(20).max())
    atr_d = compute_atr(df_1d, 14)

    # Intraday metrics
    ema20_15m = close_15m.ewm(span=20, adjust=False).mean()
    sma50_15m = close_15m.rolling(min(50, len(close_15m))).mean()
    rsi_14 = compute_rsi(close_15m, 14)

    avg_vol_20 = float(vol_15m.iloc[-21:-1].mean()) if len(vol_15m) > 21 else float(vol_15m.mean())
    recent_vol = float(vol_15m.tail(2).mean())
    rvol = round(recent_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0
    rvol = min(rvol, 9.9)

    # Today's session bars (for 15m ORB)
    last_date = df_15m.index[-1].date()
    today_bars = df_15m[df_15m.index.date == last_date]
    orb_high = float(today_bars["High"].iloc[0]) if len(today_bars) >= 1 else float(df_15m["High"].iloc[-5])
    orb_low = float(today_bars["Low"].iloc[0]) if len(today_bars) >= 1 else float(df_15m["Low"].iloc[-5])
    vwap = float(
        ((today_bars["High"] + today_bars["Low"] + today_bars["Close"]) / 3 * today_bars["Volume"]).sum()
        / max(1.0, today_bars["Volume"].sum())
    ) if len(today_bars) >= 1 else price

    # Volatility Contraction ratio (5-day range vs 15-day range)
    r5 = float((df_1d["High"].tail(5).max() - df_1d["Low"].tail(5).min()) / price)
    r15 = float((df_1d["High"].tail(15).max() - df_1d["Low"].tail(15).min()) / price)
    vcp_tightness = r5 / r15 if r15 > 0 else 1.0

    # --- Strategy Detection ---
    strategy = None
    pattern_name = ""
    pattern_name_zh = ""
    pattern_type = "triangle"
    pattern_score = 6.0
    thesis_en = ""
    thesis_zh = ""
    entry_note_en = ""
    entry_note_zh = ""

    # 1. VCP Breakout: Tight base near 20D high + upward expansion + RVOL
    if vcp_tightness <= 0.65 and price >= high_20d * 0.975 and price > ema20_d and rvol >= 1.35:
        strategy = "VCP Breakout"
        pattern_name = "Volatility Contraction Breakout"
        pattern_name_zh = "波動率收縮突破 (VCP)"
        pattern_type = "triangle"
        pattern_score = min(9.8, 7.6 + (0.65 - vcp_tightness) * 5.0 + (0.5 if price >= high_20d else 0.0))
        entry_note_en = f"Breaking near 20D pivot ({high_20d:.2f}) on {rvol:.1f}x RVOL"
        entry_note_zh = f"以 {rvol:.1f} 倍量比突破 20 日樞紐位 ({high_20d:.2f})"
        thesis_en = f"Tight consolidation (5D/15D range ratio {vcp_tightness:.2f}) resolving upward above rising 20-EMA with expanding volume."
        thesis_zh = f"近期波動顯著收斂 (5日/15日波幅比 {vcp_tightness:.2f}) 並於上升 20-EMA 上方放量突破。"

    # 2. 15m ORB: Above first 15m high, above VWAP, positive momentum
    elif len(today_bars) >= 2 and price > orb_high and price >= vwap and change_pct >= 0.8 and rvol >= 1.3:
        strategy = "15m ORB"
        pattern_name = "15m Opening Range Breakout"
        pattern_name_zh = "15分鐘開盤區間突破 (ORB)"
        pattern_type = "orb"
        pattern_score = min(9.6, 7.4 + min(1.5, change_pct * 0.25) + (0.5 if price > ema20_d else 0.0))
        entry_note_en = f"Cleared 15m ORB high ({orb_high:.2f}) & holding above VWAP ({vwap:.2f})"
        entry_note_zh = f"站穩 15 分鐘開盤高點 ({orb_high:.2f}) 及 VWAP ({vwap:.2f}) 上方"
        thesis_en = f"Strong intraday opening drive clearing {orb_high:.2f} with {rvol:.1f}x relative volume and clean VWAP support."
        thesis_zh = f"早盤動能強勁，以 {rvol:.1f} 倍量比突破開盤高點 {orb_high:.2f} 並獲 VWAP 承接。"

    # 3. Trend Pullback: Uptrend (price > SMA50 & EMA20 > SMA50), near EMA10/20, bullish bounce
    elif price > sma50_d and ema20_d >= sma50_d * 0.99 and abs(price - ema10_d) / price <= 0.025 and change_pct >= 0.4:
        strategy = "Trend Pullback"
        pattern_name = "10/20-EMA Trend Pullback Reclaim"
        pattern_name_zh = "10/20 日均線趨勢回踩反彈"
        pattern_type = "pullback"
        pattern_score = min(9.2, 7.3 + (0.8 if 50 <= rsi_14 <= 66 else 0.3) + (0.5 if rvol >= 1.4 else 0.0))
        entry_note_en = f"Reclaiming 10-EMA ({ema10_d:.2f}) inside established uptrend"
        entry_note_zh = f"上升趨勢中精準回踩並收復 10-EMA ({ema10_d:.2f})"
        thesis_en = f"Orderly pullback to rising 10/20-EMA above 50-SMA ({sma50_d:.2f}) with fresh buyer support."
        thesis_zh = f"穩守 50 日均線 ({sma50_d:.2f}) 上方，有序回踩 10/20-EMA 後出現買盤回流。"

    if not strategy:
        return None

    # 4. Upgrade eligible HK high-conviction breakout to CBBC Amplifier if strong momentum
    is_cbbc = False
    if item["region"] == "HK" and item["instrumentType"] == "CBBC_ELIGIBLE" and rvol >= 1.8 and change_pct >= 1.8:
        is_cbbc = True
        strategy = "CBBC Amplifier"
        safe_call = round(price * 0.89, 2)
        pattern_name = f"HK Breakout -> Bull CBBC (Call <= {safe_call})"
        pattern_name_zh = f"正股突破 → 活躍牛證 (收回價 ≤ {safe_call})"
        entry_note_en = f"Underlying breakout; pick liquid Bull CBBC with call <= {safe_call} (~11% buffer)"
        entry_note_zh = f"正股放量突破；挑選收回價 ≤ {safe_call} (約 11% 安全墊) 之活躍牛證"
        thesis_en = f"High-conviction HK breakout ({rvol:.1f}x RVOL). Consider 4x-6x Bull CBBC within 20% NAV cap to amplify absolute return."
        thesis_zh = f"港股強勢突破 (量比 {rvol:.1f}x)，可考慮於 20% 上限內配置 4–6 倍槓桿牛證放大絕對回報。"

    # --- 4-Factor Conviction Scoring (1.0 - 10.0) ---
    vol_score = round(min(9.9, max(5.5, 6.2 + (rvol - 1.0) * 1.4)), 1)
    mom_score = round(min(9.8, max(5.5, 8.8 - abs(rsi_14 - 63.0) * 0.12)), 1)
    trend_score = round(
        min(
            9.8,
            6.5
            + (1.2 if price > ema20_d else 0.0)
            + (1.0 if ema20_d > sma50_d else 0.0)
            + (0.8 if change_pct > 1.5 else 0.3),
        ),
        1,
    )
    pattern_score = round(pattern_score, 1)
    conviction = round(
        pattern_score * 0.35 + vol_score * 0.25 + mom_score * 0.20 + trend_score * 0.20,
        1,
    )

    if conviction < 6.8:
        return None

    # --- Stop-Loss & Exit Targets (ATR + Structure) ---
    atr_mult = float(item.get("atr_mult", 1.5))
    stop_atr = price - atr_d * atr_mult
    stop_struct = min(orb_low, ema20_d) if strategy == "15m ORB" else ema20_d * 0.985
    stop_loss = round(max(price * 0.91, min(price * 0.975, max(stop_atr, stop_struct * 0.99))), 2)
    risk = max(price * 0.015, price - stop_loss)
    target1 = round(price + risk * 2.0, 2)
    target2 = round(price + risk * 3.4, 2)
    stop_pct = round(((stop_loss - price) / price) * 100.0, 2)

    stop_rule_en = f"Structure / {atr_mult:.1f}x ATR invalidation ({stop_pct:.2f}%)"
    stop_rule_zh = f"技術結構 / {atr_mult:.1f} 倍 ATR 失效位 ({stop_pct:.2f}%)"
    if is_cbbc:
        stop_rule_en = f"Exit CBBC if underlying closes below {stop_loss:.2f} (well above call)"
        stop_rule_zh = f"若正股跌破 {stop_loss:.2f} 立即止損牛證 (遠離收回價)"

    exit_rule_en = "Trim 50% at T1 (2.0R), trail rest using 10-EMA close"
    exit_rule_zh = "T1 (2.0R) 先止盈 50%，餘倉以 10-EMA 移動止盈"

    # Package last 50 15m candles for real chart rendering in dashboard
    tail_50 = df_15m.tail(50).copy()
    tail_50["ema20"] = ema20_15m.tail(50)
    tail_50["sma50"] = sma50_15m.tail(50).bfill()
    vol_mean = max(1.0, float(tail_50["Volume"].mean()))
    bars_payload = []
    for idx_i, (_, row) in enumerate(tail_50.iterrows()):
        bars_payload.append(
            {
                "idx": idx_i,
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "vol": round(float(row["Volume"]) / vol_mean, 2),
                "ema20": round(float(row["ema20"]), 2),
                "sma50": round(float(row["sma50"]), 2),
            }
        )

    return {
        "id": item["ticker"],
        "ticker": item["ticker"],
        "name": item["name_en"],
        "name_zh": item["name_zh"],
        "region": item["region"],
        "currency": item["currency"],
        "instrumentType": "CBBC" if is_cbbc else ("ETF" if item["instrumentType"] == "ETF" else "STOCK"),
        "sector": item["sector"],
        "strategy": strategy,
        "patternName": pattern_name,
        "patternName_zh": pattern_name_zh,
        "signalTime": now_hkt.strftime("%H:%M HKT"),
        "price": round(price, 2),
        "changePct": round(change_pct, 2),
        "rvol": rvol,
        "conviction": conviction,
        "factors": [
            {"label": "Pattern Quality", "score": pattern_score},
            {"label": "Volume Surge", "score": vol_score},
            {"label": "Momentum / RSI", "score": mom_score},
            {"label": "Sector Regime", "score": trend_score},
        ],
        "entryLow": round(price * 0.994, 2),
        "entryHigh": round(price * 1.006, 2),
        "entryNote": entry_note_en,
        "entryNote_zh": entry_note_zh,
        "stopLoss": stop_loss,
        "stopRule": stop_rule_en,
        "stopRule_zh": stop_rule_zh,
        "target1": target1,
        "target2": target2,
        "exitRule": exit_rule_en,
        "exitRule_zh": exit_rule_zh,
        "rsi": rsi_14,
        "thesis": thesis_en,
        "thesis_zh": thesis_zh,
        "patternType": pattern_type,
        "seed": sum(ord(c) for c in item["ticker"]),
        "bars": bars_payload,
    }


def send_email_alert(signals_to_alert: List[Dict[str, Any]], cfg: Dict[str, Any], now_hkt: datetime) -> bool:
    smtp_email = os.environ.get("SMTP_EMAIL", "").strip()
    smtp_pass = os.environ.get("SMTP_APP_PASSWORD", "").strip()
    to_email = os.environ.get("ALERT_TO_EMAIL", smtp_email).strip()

    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    if not to_email:
        print("[EMAIL] Skipped: ALERT_TO_EMAIL / SMTP_EMAIL not set.")
        return False

    max_buy_hkd = cfg.get("nav_hkd", 1000000) * cfg.get("max_single_pos_pct", 0.20)
    top = signals_to_alert[0]
    subject = f"[ALPHA BUY ALERT] {top['ticker']} ({top['conviction']}/10) — {top['strategy']} (+{len(signals_to_alert)-1} more)" if len(signals_to_alert) > 1 else f"[ALPHA BUY ALERT] {top['ticker']} ({top['conviction']}/10) — {top['strategy']}"

    rows_html = []
    for s in signals_to_alert:
        sym = "$" if s["currency"] == "USD" else "HK$"
        sl_pct = ((s["stopLoss"] - s["price"]) / s["price"]) * 100.0
        rr = (s["target1"] - s["price"]) / max(0.01, s["price"] - s["stopLoss"])
        rows_html.append(
            f"""
            <tr>
              <td style="padding:10px;border-bottom:1px solid #1e293b;"><strong>{s['ticker']}</strong><br><span style="color:#94a3b8;font-size:12px;">{s['name']} / {s['name_zh']}</span></td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;">{s['strategy']}</td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;font-weight:bold;color:#10b981;">{s['conviction']}/10</td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;">{sym}{s['price']:.2f} ({s['rvol']:.1f}x RVol)</td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;color:#f43f5e;">{sym}{s['stopLoss']:.2f} ({sl_pct:.1f}%)</td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;color:#34d399;">{sym}{s['target1']:.2f} ({rr:.1f}R)</td>
            </tr>
            """
        )

    dash_link = cfg.get("dashboard_url", "").strip() or "https://trumanlau.github.io/Alpha-Screener/"
    dash_btn = (
        f'<p style="margin-top:16px;"><a href="{dash_link}" style="background:#10b981;color:#052e16;padding:10px 18px;border-radius:8px;text-decoration:none;font-weight:bold;">Open Live Alpha Dashboard &rarr;</a></p>'
        if dash_link
        else ""
    )

    html = f"""
    <div style="font-family:Inter,Arial,sans-serif;background:#0b1120;color:#e2e8f0;padding:24px;border-radius:12px;">
      <h2 style="margin:0 0 6px 0;color:#ffffff;">HK &amp; US Alpha Screener — Intraday Buy Alert</h2>
      <p style="margin:0 0 16px 0;color:#94a3b8;font-size:13px;">Scan Time: {now_hkt.strftime('%Y-%m-%d %H:%M HKT')} &bull; 20% NAV Max Buy Cap: <strong>HK${max_buy_hkd:,.0f}</strong></p>
      <table style="width:100%;border-collapse:collapse;background:#111827;border-radius:8px;font-size:13px;">
        <thead>
          <tr style="text-align:left;color:#94a3b8;background:#0f172a;">
            <th style="padding:10px;">Ticker</th>
            <th style="padding:10px;">Strategy</th>
            <th style="padding:10px;">Conviction</th>
            <th style="padding:10px;">Price / RVol</th>
            <th style="padding:10px;">Stop-Loss</th>
            <th style="padding:10px;">Target 1</th>
          </tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
      {dash_btn}
      <p style="margin-top:16px;color:#64748b;font-size:11px;">Rule 3.1 Reminder: Keep &ge;3 individual stocks, &le;20% per single stock/ETF/CBBC, &le;50% cash after Week 2, regular session only.</p>
    </div>
    """

    # Primary: Resend HTTPS API (never blocked on GitHub Actions)
    if resend_key:
        try:
            body = {
                "from": "Alpha Screener <onboarding@resend.dev>",
                "to": [to_email],
                "subject": subject,
                "html": html,
            }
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
            print(f"[EMAIL] Sent via Resend for {[s['ticker'] for s in signals_to_alert]} -> {to_email}")
            return True
        except Exception as exc:
            print(f"[RESEND ERROR] {exc}")

    # Fallback: Gmail SMTP 587 STARTTLS
    if not smtp_email or not smtp_pass:
        print("[EMAIL] Skipped fallback: SMTP_EMAIL / SMTP_APP_PASSWORD not set.")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_email
    msg["To"] = to_email
    msg.attach(MIMEText(html, "html", "utf-8"))

    smtp_pass_clean = "".join(smtp_pass.split())
    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(smtp_email, smtp_pass_clean)
            server.sendmail(smtp_email, [to_email], msg.as_string())
        print(f"[EMAIL] Sent via Gmail for {[s['ticker'] for s in signals_to_alert]} -> {to_email}")
        return True
    except Exception as exc:
        print(f"[EMAIL ERROR] Could not send email ({exc}). Dashboard will still update.")
        return False


def run_scan(force_region: Optional[str] = None) -> None:
    now_hkt = datetime.now(HKT)
    cfg = load_json(ROOT / "config.json", {})
    watchlist = load_json(ROOT / "watchlist.json", [])

    if force_region:
        active_regions = ["HK", "US"] if force_region.upper() == "ALL" else [force_region.upper()]
    else:
        active_regions = detect_active_regions(now_hkt)

    if not active_regions:
        print(f"[{now_hkt.strftime('%H:%M HKT')}] Both HKEX and US regular markets are closed. Skipping scan.")
        return

    targets = [w for w in watchlist if w["region"] in active_regions]
    tickers = [w["ticker"] for w in targets]
    print(f"[{now_hkt.strftime('%H:%M HKT')}] Scanning {len(tickers)} tickers in regions={active_regions}...")

    raw_15m = yf.download(tickers, period="5d", interval="15m", group_by="ticker", threads=True, progress=False)
    raw_1d = yf.download(tickers, period="3mo", interval="1d", group_by="ticker", threads=True, progress=False)
    single = len(tickers) == 1

    signals: List[Dict[str, Any]] = []
    for item in targets:
        tk = item["ticker"]
        df_15m = extract_ticker_df(raw_15m, tk, single)
        df_1d = extract_ticker_df(raw_1d, tk, single)
        if df_15m is None or df_1d is None:
            continue
        res = analyze_ticker(item, df_15m, df_1d, now_hkt)
        if res:
            signals.append(res)

    signals.sort(key=lambda x: x["conviction"], reverse=True)
    max_out = int(cfg.get("max_signals_output", 25))
    signals = signals[:max_out]

    # Cooldown filtering for email alerts
    history_path = DATA_DIR / "alert_history.json"
    history: Dict[str, str] = load_json(history_path, {})
    min_conv = float(cfg.get("min_conviction_alert", 8.0))
    cooldown = timedelta(minutes=int(cfg.get("cooldown_minutes", 120)))

    to_alert: List[Dict[str, Any]] = []
    for s in signals:
        if s["conviction"] < min_conv:
            continue
        last_iso = history.get(s["ticker"])
        if last_iso:
            try:
                last_dt = datetime.fromisoformat(last_iso)
                if now_hkt - last_dt < cooldown:
                    continue
            except Exception:
                pass
        to_alert.append(s)

    if to_alert:
        sent = send_email_alert(to_alert, cfg, now_hkt)
        if sent:
            for s in to_alert:
                history[s["ticker"]] = now_hkt.isoformat()
            save_json(history_path, history)

    # Preserve the other market's latest signals so HK & US stay visible side-by-side
    existing_payload = load_json(DATA_DIR / "signals.json", {})
    prev_signals = existing_payload.get("signals", []) if isinstance(existing_payload, dict) else []
    kept_other_market = [s for s in prev_signals if s.get("region") not in active_regions]
    merged_signals = signals + kept_other_market
    merged_signals.sort(key=lambda x: x.get("conviction", 0), reverse=True)
    merged_signals = merged_signals[:max_out]

    # Save live signals.json for GitHub Pages / local dashboard
    payload = {
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "active_regions": active_regions,
        "scanned_count": len(tickers),
        "signals": merged_signals,
        "recent_alerts": [
            {
                "id": f"live-{s['ticker']}-{now_hkt.strftime('%H%M')}",
                "time": s["signalTime"],
                "ticker": s["ticker"],
                "strategy": s["strategy"],
                "conviction": s["conviction"],
                "price": f"{'$' if s['currency']=='USD' else 'HK$'}{s['price']:.2f}",
                "stop": f"{'$' if s['currency']=='USD' else 'HK$'}{s['stopLoss']:.2f}",
                "target": f"{'$' if s['currency']=='USD' else 'HK$'}{s['target1']:.2f}",
                "channel": "Gmail + Live Dashboard",
                "unread": True,
            }
            for s in merged_signals
            if s.get("conviction", 0) >= min_conv
        ][:12],
    }
    save_json(DATA_DIR / "signals.json", payload)
    print(f"[{now_hkt.strftime('%H:%M HKT')}] Done. Found {len(signals)} setups ({len(to_alert)} new >= {min_conv}/10).")


def main() -> None:
    parser = argparse.ArgumentParser(description="HK & US Alpha Screener Live Scanner")
    parser.add_argument("--force", choices=["ALL", "HK", "US"], default=None, help="Force scan even outside regular hours")
    parser.add_argument("--loop", action="store_true", help="Run continuously every 15 minutes locally")
    args = parser.parse_args()

    if args.loop:
        print("Starting 15-minute local auto-scan loop (Ctrl+C to stop)...")
        while True:
            try:
                run_scan(args.force)
            except Exception as exc:
                print(f"[ERROR] Scan failed: {exc}")
            time.sleep(15 * 60)
    else:
        run_scan(args.force)


if __name__ == "__main__":
    main()
