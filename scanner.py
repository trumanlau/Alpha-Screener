#!/usr/bin/env python3
"""
HK & US Alpha Screener — Option C Multi-Strategy & Walk-Forward ML Scanner
Designed for the 2-Month Absolute Return Competition (Rule 3.1 Compliant).

Strategies (3-Year Backtested):
  1. Oversold Reversal  — All-weather panic washout on primary-uptrend stocks (64.5% win, Hybrid 5-EMA exit)
  2. RS Pullback        — Uptrending 60D RS leaders pulling back to 10-EMA (64.2% win, Hybrid 5-EMA exit)
  3. BB Squeeze         — Volatility squeeze breakout in Strong Bull regime only (PF 1.62, 20-EMA trail)
  4. 20D Trend          — 20-day trend breakout in Strong Bull regime only (PF 1.70, 20-EMA trail)
  5. HK Bear CBBC       — Dead-cat bounce fade via HK Bear CBBC in Deep Bear only (59.7% win, DD hedge)

Usage:
  python scanner.py                  # Auto-detects active HK or US regular session
  python scanner.py --force ALL      # Force scan both HK & US (for testing anytime)
  python scanner.py --force HK       # Force scan HKEX only
  python scanner.py --force US       # Force scan US only
  python scanner.py --loop           # Run continuously every 15 minutes locally
"""

import argparse
import json
import math
import os
import smtplib
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

import alert_dedupe
from signal_lifecycle import empty_state, lifecycle_payload, update_lifecycle
from whale_flow import WhaleFlowEvidence

HKT = pytz.timezone("Asia/Hong_Kong")
US_EAST = pytz.timezone("America/New_York")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

INVERSE_TICKERS = {"SQQQ", "SOXS", "LABD", "7552.HK", "7500.HK"}
BULL_LEV_TICKERS = {"TQQQ", "SOXL", "LABU", "NVDL", "TSLL", "UPRO", "7226.HK", "7200.HK"}


def load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def bar_epoch(ts: Any) -> Optional[int]:
    """Epoch seconds for a bar's index timestamp (None when unusable).

    yfinance intraday indexes are tz-aware; a naive stamp is read as UTC
    rather than dropped, so the dashboard always gets a real time axis.
    """
    try:
        if getattr(ts, "tzinfo", None) is None:
            ts = ts.tz_localize("UTC")
        return int(ts.timestamp())
    except Exception:
        return None


def package_bars(tail: pd.DataFrame) -> List[Dict[str, Any]]:
    """Package the packaged 15m tail bars for signals.json.

    Keeps each bar's REAL timestamp ("ts", epoch seconds) — the previous
    packaging dropped it, which forced the dashboard to fabricate a
    backwards-from-now time axis that ignored sessions and timezones.
    "vol" stays the dashboard's RVol convention (bar volume over the
    tail's mean volume).
    """
    if tail is None or len(tail) == 0:
        return []
    vol_mean = max(1.0, float(tail["Volume"].fillna(0).mean()))
    out: List[Dict[str, Any]] = []
    for idx_i, (bar_ts, row) in enumerate(tail.iterrows()):
        out.append(
            {
                "idx": idx_i,
                "ts": bar_epoch(bar_ts),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "vol": round(float(row["Volume"]) / vol_mean, 2) if not pd.isna(row["Volume"]) else 1.0,
                "ema20": round(float(row["ema20"]), 2),
                "sma50": round(float(row["sma50"]), 2),
            }
        )
    return out


def detect_active_regions(now_hkt: datetime) -> List[str]:
    """Return active regular-session markets based on real HK and NY wall-clock hours."""
    regions: List[str] = []

    # HKEX Regular Hours: Mon-Fri 09:30-12:15 and 13:00-16:25 HKT (grace buffer for delayed cloud runs)
    if now_hkt.weekday() < 5:
        hm = now_hkt.hour * 60 + now_hkt.minute
        if (9 * 60 + 30 <= hm <= 12 * 60 + 15) or (13 * 60 <= hm <= 16 * 60 + 25):
            regions.append("HK")

    # US Regular Hours: Mon-Fri 09:30-16:25 America/New_York (handles DST automatically + close grace buffer)
    now_ny = now_hkt.astimezone(US_EAST)
    if now_ny.weekday() < 5:
        ny_hm = now_ny.hour * 60 + now_ny.minute
        if 9 * 60 + 30 <= ny_hm <= 16 * 60 + 25:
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


def compute_benchmark_regime(df_idx: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Classify benchmark index into STRONG BULL / NEUTRAL / DEEP BEAR."""
    default = {
        "label": "NEUTRAL",
        "bull": False,
        "strong_bull": False,
        "deep_bear": False,
        "dist50": 0.0,
        "ret20": 0.0,
    }
    if df_idx is None or len(df_idx) < 55:
        return default

    c = df_idx["Close"].to_numpy(dtype=float)
    e20 = df_idx["Close"].ewm(span=20, adjust=False).mean().to_numpy(dtype=float)
    s50 = df_idx["Close"].rolling(50, min_periods=20).mean().to_numpy(dtype=float)

    price = c[-1]
    dist50 = ((price - s50[-1]) / s50[-1]) * 100.0 if s50[-1] > 0 else 0.0
    ret20 = ((price / c[-21]) - 1.0) * 100.0 if len(c) > 21 and c[-21] > 0 else 0.0
    e20_slope = ((e20[-1] - e20[-6]) / e20[-6]) * 100.0 if len(e20) > 6 and e20[-6] > 0 else 0.0

    bull = bool((price > s50[-1]) and (e20_slope >= -0.3))
    strong_bull = bool(bull and (ret20 > 1.0))
    deep_bear = bool((price < s50[-1]) and (e20[-1] < s50[-1]))

    if strong_bull:
        label = "STRONG BULL"
    elif deep_bear:
        label = "DEEP BEAR"
    elif bull:
        label = "BULL"
    else:
        label = "CHOP / BEAR"

    return {
        "label": label,
        "bull": bull,
        "strong_bull": strong_bull,
        "deep_bear": deep_bear,
        "dist50": round(dist50, 2),
        "ret20": round(ret20, 2),
        "below_e20": bool(price < e20[-1]),
        "below_s50": bool(price < s50[-1]),
        "e20_falling": bool(e20_slope < 0.0),
        "ret5": round(((price / c[-6]) - 1.0) * 100.0, 2) if len(c) > 6 and c[-6] > 0 else 0.0,
    }


def compute_rule_of_16(
    df_spy: Optional[pd.DataFrame], df_vix: Optional[pd.DataFrame]
) -> Dict[str, Any]:
    """Rule of 16 (Prior VIX / 16 = 1-day 1-sigma expected move %) — Signal vs. Noise detector."""
    default = {
        "prev_vix": 20.0,
        "exp_move_pct": 1.25,
        "spy_ret1_pct": 0.0,
        "z_sigma": 0.0,
        "state": "NOISE",
        "direction": "FLAT",
        "hint_en": "Normal move inside priced-in 1-day options range (ignore noise).",
        "hint_zh": "波動落於期權定價預期區間內，屬正常雜訊，無需過度反應。",
    }
    if df_spy is None or len(df_spy) < 2 or df_vix is None or len(df_vix) < 1:
        return default

    prev_vix = float(df_vix["Close"].iloc[-2]) if len(df_vix) >= 2 else float(df_vix["Close"].iloc[-1])
    exp_move_pct = max(0.25, prev_vix / 16.0)
    spy_c = df_spy["Close"].to_numpy(dtype=float)
    spy_ret1 = ((spy_c[-1] / spy_c[-2]) - 1.0) * 100.0 if spy_c[-2] > 0 else 0.0
    z_sigma = spy_ret1 / exp_move_pct
    abs_z = abs(z_sigma)
    direction = "UP" if spy_ret1 > 0 else ("DOWN" if spy_ret1 < 0 else "FLAT")

    if abs_z >= 2.0:
        state = "VOL SHOCK"
        if direction == "DOWN":
            hint_en = "Extreme >=2σ panic drop — dealers offside; historically 80% 5D bounce. Do not panic-sell lows; watch Oversold Reversals."
            hint_zh = "極端 ≥2σ 恐慌急跌 — 莊家被迫對沖，歷史 5 日反彈機率達 80%。切勿低位恐慌止損，留意超賣反彈機會。"
        else:
            hint_en = "Extreme >=2σ short-squeeze spike — do not chase; good window to trim/lock profits."
            hint_zh = "極端 ≥2σ 逼空急升 — 切勿盲目追高，適合逢高分批鎖定利潤。"
    elif abs_z >= 1.25:
        state = "SIGNAL"
        if direction == "DOWN":
            hint_en = "Real downside flow broke outside 1-day expected range — avoid rushing dip-buys; respect Correction Warnings."
            hint_zh = "真實賣壓跌破單日預期區間 — 避免急於撈底，請嚴守大市調整風控預警。"
        else:
            hint_en = "Real institutional buying broke outside 1-day expected range — constructive confirmation for longs."
            hint_zh = "真實買盤向上突破單日預期區間 — 屬正面資金流入訊號。"
    else:
        state = "NOISE"
        hint_en = "Inside priced-in 1-day options range (VIX/16) — normal intraday noise, stick to your plan."
        hint_zh = "落於單日期權預期波幅 (VIX÷16) 內 — 屬正常市場雜訊，按原定計劃執行即可。"

    return {
        "prev_vix": round(prev_vix, 2),
        "exp_move_pct": round(exp_move_pct, 2),
        "spy_ret1_pct": round(spy_ret1, 2),
        "z_sigma": round(z_sigma, 2),
        "state": state,
        "direction": direction,
        "hint_en": hint_en,
        "hint_zh": hint_zh,
    }


def compute_leading_indicators(
    df_vix: Optional[pd.DataFrame],
    df_vix3m: Optional[pd.DataFrame],
    df_hyg: Optional[pd.DataFrame],
    df_ief: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """2 Proven 12-Year Leading Warning Indicators: VIX Term Structure (^VIX/^VIX3M) & Credit Stress (HYG/IEF)."""
    vix_ratio = 0.0
    vix_ratio_chg5 = 0.0
    vix3m_val = 0.0
    vix_inverted = False
    vix_early_spike = False

    if df_vix is not None and df_vix3m is not None and len(df_vix) >= 6 and len(df_vix3m) >= 6:
        v_s = df_vix["Close"].dropna()
        v3_s = df_vix3m["Close"].reindex(v_s.index).ffill().dropna()
        common = v_s.index.intersection(v3_s.index)
        if len(common) >= 6:
            ratio_s = v_s.loc[common] / v3_s.loc[common].replace(0, np.nan)
            ratio_s = ratio_s.dropna()
            if len(ratio_s) >= 6:
                vix_ratio = float(ratio_s.iloc[-1])
                vix_ratio_chg5 = float(ratio_s.iloc[-1] - ratio_s.iloc[-6])
                vix3m_val = float(v3_s.loc[common].iloc[-1])
                vix_inverted = bool(vix_ratio >= 1.00)
                vix_early_spike = bool((vix_ratio >= 0.94) and (vix_ratio_chg5 > 0.05))

    credit_stress = False
    credit_below50 = False
    credit_ret10 = 0.0
    if df_hyg is not None and df_ief is not None and len(df_hyg) >= 55 and len(df_ief) >= 55:
        h_s = df_hyg["Close"].dropna()
        i_s = df_ief["Close"].reindex(h_s.index).ffill().dropna()
        common = h_s.index.intersection(i_s.index)
        if len(common) >= 55:
            cred = (h_s.loc[common] / i_s.loc[common].replace(0, np.nan)).dropna()
            if len(cred) >= 55:
                c_e20 = float(cred.ewm(span=20, adjust=False).mean().iloc[-1])
                c_s50 = float(cred.rolling(50).mean().iloc[-1])
                c_now = float(cred.iloc[-1])
                c_prev10 = float(cred.iloc[-11])
                credit_ret10 = ((c_now / c_prev10) - 1.0) * 100.0 if c_prev10 > 0 else 0.0
                credit_below50 = bool(c_now < c_s50)
                credit_stress = bool((c_now < c_e20) and credit_below50 and (credit_ret10 <= -1.2))

    triggers_en: List[str] = []
    triggers_zh: List[str] = []
    if vix_inverted:
        triggers_en.append("VIX Curve Inverted")
        triggers_zh.append("VIX 期限倒掛")
    elif vix_early_spike:
        triggers_en.append("Options Stress Spike")
        triggers_zh.append("期權壓力急升")
    if credit_stress:
        triggers_en.append("Credit Stress")
        triggers_zh.append("信用利差走闊")

    if vix_inverted or (vix_early_spike and credit_stress):
        level = "RED"
        hint_en = "Leading crash warning active (12Y backtest: 2.1x normal crash odds). Prioritize capital defense & tighten stops."
        hint_zh = "領先調整預警生效（12年回測：大跌風險為平日 2.1 倍）。優先防守資金並收緊止損。"
    elif vix_early_spike or credit_stress:
        level = "AMBER"
        hint_en = "Early institutional stress detected ahead of index breakdown. Avoid chasing extended longs."
        hint_zh = "領先於指數破位前偵測到機構避險壓力。避免追高，留意保護利潤。"
    else:
        level = "CALM"
        hint_en = "Options term structure (VIX/VIX3M) and high-yield credit (HYG/IEF) are both calm."
        hint_zh = "期權波動率曲線 (VIX/VIX3M) 及高收益債信用指標 (HYG/IEF) 均處平穩狀態。"

    return {
        "level": level,
        "vix_ratio": round(vix_ratio, 3),
        "vix_ratio_chg5": round(vix_ratio_chg5, 3),
        "vix3m": round(vix3m_val, 2),
        "vix_inverted": vix_inverted,
        "vix_early_spike": vix_early_spike,
        "credit_stress": credit_stress,
        "credit_below50": credit_below50,
        "credit_ret10_pct": round(credit_ret10, 2),
        "triggers_en": triggers_en,
        "triggers_zh": triggers_zh,
        "hint_en": hint_en,
        "hint_zh": hint_zh,
    }


def compute_market_risk(
    regime: Dict[str, Any],
    breadth50_pct: float,
    region: str,
    vix_val: float,
    vol_shock_z: float = 0.0,
    leading: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Market Correction Early-Warning Score (0-100): Trend, Breadth, Rule-of-16 & 2 Proven Leading Indicators."""
    score = 0
    reasons_en: List[str] = []
    reasons_zh: List[str] = []

    if regime.get("below_e20"):
        score += 25
        reasons_en.append("Index < 20-EMA")
        reasons_zh.append("指數跌穿 20-EMA")
    if regime.get("below_s50"):
        score += 25
        reasons_en.append("Index < 50-SMA")
        reasons_zh.append("指數跌穿 50 日線")
    if regime.get("e20_falling"):
        score += 15
        reasons_en.append("20-EMA turning down")
        reasons_zh.append("20-EMA 轉弱下行")

    if breadth50_pct < 45.0:
        score += 20
        reasons_en.append(f"Weak breadth ({breadth50_pct:.0f}% > 50-SMA)")
        reasons_zh.append(f"市寬轉弱 ({breadth50_pct:.0f}% 高於50日線)")
    elif breadth50_pct < 55.0:
        score += 10
        reasons_en.append(f"Narrowing breadth ({breadth50_pct:.0f}%)")
        reasons_zh.append(f"市寬收窄 ({breadth50_pct:.0f}%)")

    if region == "US":
        if vix_val >= 22.0:
            score += 15
            reasons_en.append(f"Elevated VIX ({vix_val:.1f})")
            reasons_zh.append(f"VIX 恐慌升溫 ({vix_val:.1f})")
        elif vix_val >= 18.0:
            score += 8
            reasons_en.append(f"Rising VIX ({vix_val:.1f})")
            reasons_zh.append(f"VIX 偏高 ({vix_val:.1f})")
        if vol_shock_z <= -1.5:
            score += 10
            reasons_en.append(f"Heavy selling ({abs(vol_shock_z):.1f}x expected)")
            reasons_zh.append(f"賣壓超預期 ({abs(vol_shock_z):.1f}倍)")
        if leading:
            if leading.get("vix_inverted"):
                score += 15
                reasons_en.append(f"VIX curve inverted ({leading.get('vix_ratio', 0):.2f})")
                reasons_zh.append(f"VIX 期限倒掛 ({leading.get('vix_ratio', 0):.2f})")
            elif leading.get("vix_early_spike"):
                score += 10
                reasons_en.append(f"VIX curve spike ({leading.get('vix_ratio', 0):.2f})")
                reasons_zh.append(f"期權曲線急升 ({leading.get('vix_ratio', 0):.2f})")
            if leading.get("credit_stress"):
                score += 15
                reasons_en.append(f"Credit stress HYG/IEF ({leading.get('credit_ret10_pct', 0):+.1f}%)")
                reasons_zh.append(f"信用壓力 HYG/IEF ({leading.get('credit_ret10_pct', 0):+.1f}%)")
    else:
        if float(regime.get("ret5", 0.0)) < -2.5:
            score += 15
            reasons_en.append(f"5D drop ({regime.get('ret5', 0.0):.1f}%)")
            reasons_zh.append(f"5日急跌 ({regime.get('ret5', 0.0):.1f}%)")

    if score >= 70:
        level = "RED"
        action_en = "CORRECTION WARNING — Trim weak longs, tighten stops, hold defensive cash (40-50%)"
        action_zh = "大市調整預警 — 減持弱勢多單、收緊止損，保持防禦性現金 (40-50%)"
    elif score >= 45:
        level = "AMBER"
        action_en = "CAUTION — Pullback risk rising; lock profits on extended winners & avoid chasing"
        action_zh = "警戒信號 — 回調風險升溫；逢高鎖定利潤，切勿追高"
    else:
        level = "GREEN"
        action_en = "RISK-ON — Trend & breadth healthy"
        action_zh = "市況健康 — 趨勢與市寬良好"

    return {
        "score": int(min(100, score)),
        "level": level,
        "breadth50": round(breadth50_pct, 1),
        "reasons_en": reasons_en,
        "reasons_zh": reasons_zh,
        "action_en": action_en,
        "action_zh": action_zh,
    }


def score_with_ml(
    feat_dict: Dict[str, float],
    strategy: str,
    ml_model: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute calibrated ML win probability and expected-return conviction score (1.0 - 9.9)."""
    if ml_model and "features" in ml_model and "coef" in ml_model:
        feats = ml_model["features"]
        means = ml_model["scaler_mean"]
        scales = ml_model["scaler_scale"]
        coefs = ml_model["coef"]
        z = float(ml_model.get("intercept", 0.0))
        for fname, mu, sc, w in zip(feats, means, scales, coefs):
            val = float(feat_dict.get(fname, 0.0))
            z += ((val - mu) / (sc if sc > 1e-9 else 1.0)) * w
        z = max(-10.0, min(10.0, z))
        p_win = 1.0 / (1.0 + math.exp(-z))
        p_win = max(0.18, min(0.85, p_win))

        payoff = ml_model.get("strategy_payoffs", {}).get(
            strategy, {"avg_win_pct": 4.8, "avg_loss_pct": 4.8}
        )
        avg_w = float(payoff.get("avg_win_pct", 4.8))
        avg_l = float(payoff.get("avg_loss_pct", 4.8))
        exp_ret = p_win * avg_w - (1.0 - p_win) * avg_l
        penalty = float(ml_model.get("strategy_penalties", {}).get(strategy, 0.0))
        conviction = round(max(1.0, min(9.9, 6.6 + exp_ret * 0.9 + penalty)), 1)
        return {
            "p_win_pct": round(p_win * 100.0, 1),
            "exp_ret_pct": round(exp_ret, 2),
            "conviction": conviction,
        }

    # Clean fallback if data/ml_model.json has not been generated yet
    p_fallback = 0.62 if strategy in ("Oversold Reversal", "RS Pullback") else (0.58 if strategy == "HK Bear CBBC" else 0.42)
    exp_ret = 1.4
    return {
        "p_win_pct": round(p_fallback * 100.0, 1),
        "exp_ret_pct": exp_ret,
        "conviction": 7.9,
    }


def analyze_ticker(
    item: Dict[str, Any],
    df_15m: pd.DataFrame,
    df_1d: pd.DataFrame,
    regime: Dict[str, Any],
    vix_val: float,
    ml_model: Optional[Dict[str, Any]],
    now_hkt: datetime,
    leading_stressed: bool = False,
    leading: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Run Option C 5-Strategy Detector + Walk-Forward ML Scoring."""
    tk = item["ticker"]
    if tk in INVERSE_TICKERS or tk in BULL_LEV_TICKERS:
        return None
    if len(df_1d) < 85:
        return None

    close_15m = df_15m["Close"]
    price = float(close_15m.iloc[-1])
    if price <= 0:
        return None

    # Sync latest daily bar with live intraday price
    df_d = df_1d.copy()
    df_d["Volume"] = df_d["Volume"].fillna(0)
    last_15m_date = df_15m.index[-1].date()
    today_15m = df_15m[df_15m.index.date == last_15m_date]
    today_high = float(today_15m["High"].max()) if len(today_15m) else price
    today_low = float(today_15m["Low"].min()) if len(today_15m) else price

    if df_d.index[-1].date() == last_15m_date:
        df_d.iloc[-1, df_d.columns.get_loc("Close")] = price
        df_d.iloc[-1, df_d.columns.get_loc("High")] = max(float(df_d["High"].iloc[-1]), today_high)
        df_d.iloc[-1, df_d.columns.get_loc("Low")] = min(float(df_d["Low"].iloc[-1]), today_low)

    daily_close = df_d["Close"]
    daily_high = df_d["High"]
    daily_low = df_d["Low"]
    daily_vol = df_d["Volume"]

    prev_day_close = float(daily_close.iloc[-2]) if len(daily_close) >= 2 else price
    change_pct = ((price - prev_day_close) / prev_day_close) * 100.0 if prev_day_close > 0 else 0.0
    ret5 = ((price / float(daily_close.iloc[-6])) - 1.0) * 100.0 if len(daily_close) >= 6 else 0.0
    ret20 = ((price / float(daily_close.iloc[-21])) - 1.0) * 100.0 if len(daily_close) >= 21 else 0.0
    ret60 = ((price / float(daily_close.iloc[-61])) - 1.0) * 100.0 if len(daily_close) >= 61 else 0.0
    rs20 = ret20 - float(regime.get("ret20", 0.0))

    ema5_d = float(daily_close.ewm(span=5, adjust=False).mean().iloc[-1])
    ema10_d = float(daily_close.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20_series = daily_close.ewm(span=20, adjust=False).mean()
    ema20_d = float(ema20_series.iloc[-1])
    sma50_d = float(daily_close.rolling(50, min_periods=20).mean().iloc[-1])
    sma200_d = float(daily_close.rolling(200, min_periods=80).mean().iloc[-1])
    std20_series = daily_close.rolling(20, min_periods=10).std().fillna(0)
    bb_up_series = ema20_series + 2.0 * std20_series
    bb_lo_series = ema20_series - 2.0 * std20_series
    bb_up = float(bb_up_series.iloc[-1])
    bb_lo = float(bb_lo_series.iloc[-1])

    bb_width = (bb_up_series - bb_lo_series) / ema20_series.replace(0, np.nan)
    bb_w_p25_prev = float(bb_width.rolling(60, min_periods=30).quantile(0.25).iloc[-2]) if len(bb_width) >= 32 else 0.0
    bb_w_prev = float(bb_width.iloc[-2]) if len(bb_width) >= 2 else 1.0

    high_20d_prev = float(daily_high.iloc[-21:-1].max()) if len(daily_high) >= 21 else float(daily_high.max())
    atr_d = compute_atr(df_d, 14)
    rsi14_d = compute_rsi(daily_close, 14)
    rsi2_d = compute_rsi(daily_close, 2)

    avg_vol_20d = float(daily_vol.iloc[-21:-1].mean()) if len(daily_vol) >= 21 else float(daily_vol.mean())
    rvol_d = round(min(5.0, float(daily_vol.iloc[-1]) / avg_vol_20d), 2) if avg_vol_20d > 0 else 1.0

    bar_rng = float(daily_high.iloc[-1] - daily_low.iloc[-1])
    close_pos = float((price - daily_low.iloc[-1]) / bar_rng) if bar_rng > 0 else 0.5

    is_cbbc_elig = item["region"] == "HK" and item.get("instrumentType") == "CBBC_ELIGIBLE"

    # --- Option C 5-Strategy Detection ---
    strategy = None
    direction = "LONG"
    pattern_name = ""
    pattern_name_zh = ""
    pattern_type = "pullback"
    entry_note_en = ""
    entry_note_zh = ""
    thesis_en = ""
    thesis_zh = ""
    stop_mult = 2.0

    # 1. Oversold Reversal (All-Weather, 64.5% historical win, Hybrid 5-EMA exit)
    if price >= sma200_d * 0.97 and (rsi14_d <= 34.0 or (price < bb_lo and rsi2_d <= 15.0)) and ret5 <= -4.5:
        strategy = "Oversold Reversal"
        pattern_name = f"Oversold Panic Flush (RSI14 {rsi14_d:.0f} / RSI2 {rsi2_d:.0f})"
        pattern_name_zh = f"超賣恐慌洗盤反彈 (RSI14 {rsi14_d:.0f} / RSI2 {rsi2_d:.0f})"
        pattern_type = "pullback"
        stop_mult = 2.0
        entry_note_en = f"5D flush {ret5:.1f}% above 200-SMA ({sma200_d:.2f}); snapback target 5-EMA ({ema5_d:.2f})"
        entry_note_zh = f"穩守 200 日線 ({sma200_d:.2f}) 上方急跌 {ret5:.1f}%；反彈目標 5-EMA ({ema5_d:.2f})"
        thesis_en = f"High-probability mean-reversion flush (5D {ret5:.1f}%, RSI14 {rsi14_d:.1f}, RSI2 {rsi2_d:.1f}) in a primary-uptrend leader. Backtested 64.5% win rate over 3Y."
        thesis_zh = f"長期上升趨勢標的出現短線超賣急跌 (5日 {ret5:.1f}%，RSI14 {rsi14_d:.1f})，三年回測勝率 64.5%，適合快進快出博反彈。"

    # 2. RS Pullback (All-Weather 60D/20D RS leaders pulling back to 10-EMA; paused during Leading Stress)
    elif (not leading_stressed) and (ret60 >= 8.0 or rs20 >= 7.0) and rs20 >= 4.0 and price > sma50_d and sma50_d > sma200_d and rsi2_d <= 22.0 and price <= ema10_d:
        strategy = "RS Pullback"
        pattern_name = f"RS Leader Dip (RS +{rs20:.1f}%, RSI2 {rsi2_d:.0f})"
        pattern_name_zh = f"強勢領漲股回踩 (相對強弱 +{rs20:.1f}%，RSI2 {rsi2_d:.0f})"
        pattern_type = "pullback"
        stop_mult = 2.0
        entry_note_en = f"Outperforming leader (RS +{rs20:.1f}%) dipping to 10-EMA ({ema10_d:.2f})"
        entry_note_zh = f"跑贏大市領漲股 (RS +{rs20:.1f}%) 回踩 10-EMA ({ema10_d:.2f}) 低吸窗口"
        thesis_en = f"Strong institutional leader (20D RS +{rs20:.1f}%, 60D {ret60:+.1f}%) above 50/200-SMA with brief RSI(2)={rsi2_d:.0f} dip."
        thesis_zh = f"機構強勢領漲股 (20日跑贏大市 +{rs20:.1f}%，60日 {ret60:+.1f}%) 穩守 50/200 日線，短線 RSI(2)={rsi2_d:.0f} 回踩買點。"

    # 3. BB Squeeze Breakout (Strong Bull Only; paused during Leading Stress)
    elif (not leading_stressed) and regime["strong_bull"] and bb_w_prev <= bb_w_p25_prev and price > bb_up and price > sma50_d and rvol_d >= 1.3:
        strategy = "BB Squeeze"
        pattern_name = "Bollinger Squeeze Volatility Expansion"
        pattern_name_zh = "布林帶極致擠壓放量突破"
        pattern_type = "triangle"
        stop_mult = 2.0
        entry_note_en = f"Breaking upper BB ({bb_up:.2f}) out of 60D squeeze on {rvol_d:.1f}x Vol"
        entry_note_zh = f"以 {rvol_d:.1f} 倍量比向上突破 60 日布林擠壓上軌 ({bb_up:.2f})"
        thesis_en = f"Strong Bull regime ({regime['label']}). Volatility compressed to bottom quartile then expanded upward above 50-SMA — ride trend with 20-EMA trail."
        thesis_zh = f"強牛市況 ({regime['label']}) 下波動率壓縮至 60 日低位後放量向上突破，建議以 20-EMA 移動止盈捕捉主升浪。"

    # 4. 20D Trend Breakout (Strong Bull Only; paused during Leading Stress)
    elif (not leading_stressed) and regime["strong_bull"] and price > high_20d_prev and price > sma50_d and price > sma200_d and rs20 >= 3.0:
        strategy = "20D Trend"
        pattern_name = f"20-Day High Trend Breakout (RS +{rs20:.1f}%)"
        pattern_name_zh = f"20 日新高趨勢突破 (跑贏大市 +{rs20:.1f}%)"
        pattern_type = "orb"
        stop_mult = 2.5
        entry_note_en = f"Cleared 20D high ({high_20d_prev:.2f}) in Strong Bull tape"
        entry_note_zh = f"強牛市況中突破 20 日高點 ({high_20d_prev:.2f})"
        thesis_en = f"Confirmed Strong Bull breakout above 20D high ({high_20d_prev:.2f}) & 50/200-SMA with +{rs20:.1f}% relative strength. Wide 20-EMA trail lets big winners run."
        thesis_zh = f"強牛市況下放量突破 20 日新高 ({high_20d_prev:.2f})，相對大市強勢 +{rs20:.1f}%，以寬鬆 20-EMA 追蹤趨勢利潤。"

    # 5. HK Bear CBBC Fade (Deep Bear HK Only, 59.7% win, drawdown hedge)
    elif is_cbbc_elig and regime["deep_bear"] and price < sma50_d and ema20_d < sma50_d and rsi2_d >= 82.0 and ret5 >= 3.5 and price >= ema10_d:
        strategy = "HK Bear CBBC"
        direction = "BEAR"
        safe_call = round(price * 1.11, 2)
        pattern_name = f"Bear Rally Fade -> Bear CBBC (Call >= {safe_call})"
        pattern_name_zh = f"熊市反彈遇阻 → 活躍熊證 (收回價 ≥ {safe_call})"
        pattern_type = "triangle"
        stop_mult = 2.0
        entry_note_en = f"Weak HK stock popped +{ret5:.1f}% (RSI2 {rsi2_d:.0f}); pick Bear CBBC call >= {safe_call}"
        entry_note_zh = f"弱勢港股反彈 +{ret5:.1f}% (RSI2 {rsi2_d:.0f})；挑選收回價 ≥ {safe_call} 熊證"
        thesis_en = f"HSI in Deep Bear regime. Downtrending stock (<50-SMA, 20-EMA<50-SMA) overbought on dead-cat bounce — fade back toward 5-EMA ({ema5_d:.2f}) as bear-market hedge."
        thesis_zh = f"恒指處於深度熊市，弱勢股短線超買反彈 (RSI2 {rsi2_d:.0f})，以活躍熊證博回落至 5-EMA ({ema5_d:.2f}) 對沖組合回撤。"

    if not strategy:
        return None

    # --- Build ML Feature Vector (Supports Gen-1 Base, Gen-2 Macro Leading & Gen-3 Interactions) ---
    lead_d = leading or {}
    vix_ratio_f = float(lead_d.get("vix_ratio", 0.90) or 0.90)
    vix_chg5_f = float(lead_d.get("vix_ratio_chg5", 0.0) or 0.0)
    cred_ret10_f = float(lead_d.get("credit_ret10_pct", 0.0) or 0.0)
    cred_b50_f = 1.0 if lead_d.get("credit_below50") else 0.0
    dist_s200_f = float(((price - sma200_d) / sma200_d) * 100.0) if sma200_d > 0 else 0.0
    s_ov = 1.0 if strategy == "Oversold Reversal" else 0.0
    s_pb = 1.0 if strategy == "RS Pullback" else 0.0
    s_sq = 1.0 if strategy == "BB Squeeze" else 0.0
    s_tr = 1.0 if strategy == "20D Trend" else 0.0
    s_cb = 1.0 if strategy == "HK Bear CBBC" else 0.0

    feat_dict = {
        "rsi14": float(rsi14_d),
        "rsi2": float(rsi2_d),
        "dist_e10_atr": float((price - ema10_d) / max(1e-6, atr_d)),
        "dist_e20_atr": float((price - ema20_d) / max(1e-6, atr_d)),
        "dist_s50_pct": float(((price - sma50_d) / sma50_d) * 100.0) if sma50_d > 0 else 0.0,
        "dist_s200_pct": dist_s200_f,
        "atr_pct": float((atr_d / price) * 100.0),
        "ret1": float(change_pct),
        "ret5": float(ret5),
        "ret20": float(ret20),
        "rs20": float(rs20),
        "rvol": float(rvol_d),
        "close_pos": float(close_pos),
        "idx_dist50": float(regime["dist50"]),
        "idx_ret20": float(regime["ret20"]),
        "idx_bull": 1.0 if regime["bull"] else 0.0,
        "vix": float(vix_val),
        "is_hk": 1.0 if item["region"] == "HK" else 0.0,
        "strat_oversold": s_ov,
        "strat_pullback": s_pb,
        "strat_squeeze": s_sq,
        "strat_trend": s_tr,
        "strat_bear_cbbc": s_cb,
        "vix_ratio": vix_ratio_f,
        "vix_curve_chg5": vix_chg5_f,
        "credit_ret10": cred_ret10_f,
        "credit_below50": cred_b50_f,
        "ix_oversold_x_vix": s_ov * float(vix_val),
        "ix_trend_x_rs": s_tr * float(rs20),
        "ix_mom_x_vixratio": (s_tr + s_sq + s_pb) * vix_ratio_f,
        "ix_pullback_x_dist200": s_pb * dist_s200_f,
        "ix_cbbc_x_hkdist50": s_cb * float(regime["dist50"]),
    }
    ml_res = score_with_ml(feat_dict, strategy, ml_model)
    conviction = ml_res["conviction"]
    if conviction < 6.8:
        return None

    # --- Transparent 4-Factor Sub-Scores (Aligned With Real Backtest Drivers) ---
    regime_vix_score = round(min(9.8, max(5.0, 6.2 + (vix_val - 15.0) * 0.14 + (1.0 if (regime["strong_bull"] or strategy == "Oversold Reversal" or direction == "BEAR") else 0.0))), 1)
    if direction == "BEAR":
        stretch_score = round(min(9.8, max(5.5, 6.0 + (rsi2_d - 75.0) * 0.15)), 1)
    elif strategy in ("Oversold Reversal", "RS Pullback"):
        stretch_score = round(min(9.8, max(5.5, 9.2 - rsi2_d * 0.08 - max(0.0, feat_dict["dist_e10_atr"]) * 1.0)), 1)
    else:
        stretch_score = round(min(9.8, max(5.5, 7.2 + min(2.0, rvol_d * 0.8))), 1)
    rs_score = round(min(9.8, max(5.0, 7.0 + (-rs20 if direction == "BEAR" else rs20) * 0.12)), 1)
    trend_q_score = round(min(9.8, max(5.0, 6.5 + (1.2 if price >= sma200_d else 0.0) + (1.0 if (price > sma50_d if direction == "LONG" else price < sma50_d) else 0.0) + (0.6 if feat_dict["atr_pct"] < 5.5 else -0.4))), 1)

    # --- Volatility-Floor Stop-Loss & Strategy-Matched Exit Rules ---
    if direction == "BEAR":
        stop_loss = round(min(price * 1.09, max(price * 1.035, price + atr_d * stop_mult)), 2)
        risk = max(price * 0.02, stop_loss - price)
        target1 = round(min(ema5_d, price - risk * 0.9), 2)
        if target1 >= price:
            target1 = round(price - risk * 1.2, 2)
        target2 = round(price - risk * 2.2, 2)
        stop_pct = round(((stop_loss - price) / price) * 100.0, 2)
        stop_rule_en = f"Exit Bear CBBC if underlying closes above {stop_loss:.2f} (+{stop_pct:.1f}%, well below call)"
        stop_rule_zh = f"若正股升破 {stop_loss:.2f} (+{stop_pct:.1f}%) 立即止損熊證 (遠離收回價)"
        exit_rule_en = f"Take profit when underlying drops below 5-EMA ({ema5_d:.2f}) or RSI(2) < 30 (max 7d)"
        exit_rule_zh = f"正股跌穿 5-EMA ({ema5_d:.2f}) 或 RSI(2) < 30 即獲利離場 (最長持倉 7 日)"
    else:
        stop_loss = round(max(price * 0.90, min(price * 0.96, price - atr_d * stop_mult)), 2)
        risk = max(price * 0.02, price - stop_loss)
        stop_pct = round(((stop_loss - price) / price) * 100.0, 2)
        if strategy in ("Oversold Reversal", "RS Pullback"):
            target1 = round(max(ema5_d, price + risk * 1.0), 2)
            target2 = round(price + risk * 2.5, 2)
            stop_rule_en = f"{stop_mult:.1f}x ATR volatility floor ({stop_pct:.2f}%)"
            stop_rule_zh = f"{stop_mult:.1f} 倍 ATR 波幅底線止損 ({stop_pct:.2f}%)"
            exit_rule_en = f"Trim 60% on close > 5-EMA ({ema5_d:.2f}) & move SL to BE; trail 40% to T2 / 10-EMA (max 9-10d)"
            exit_rule_zh = f"收市站上 5-EMA ({ema5_d:.2f}) 先止盈 60% 並推保本；餘倉看 T2 或 10-EMA 追蹤"
        else:
            target1 = round(price + risk * 2.0, 2)
            target2 = round(price + risk * 3.5, 2)
            stop_rule_en = f"Wide {stop_mult:.1f}x ATR trend stop ({stop_pct:.2f}%)"
            stop_rule_zh = f"寬幅 {stop_mult:.1f} 倍 ATR 趨勢止損 ({stop_pct:.2f}%)"
            exit_rule_en = f"Ride trend — trail entire position using daily close < 20-EMA ({ema20_d:.2f})"
            exit_rule_zh = f"順勢持有 — 以日線收穿 20-EMA ({ema20_d:.2f}) 作為移動止盈"

    # Package last 50 15m candles for real chart rendering in dashboard
    ema20_15m = close_15m.ewm(span=20, adjust=False).mean()
    sma50_15m = close_15m.rolling(min(50, len(close_15m))).mean()
    tail_50 = df_15m.tail(50).copy()
    tail_50["ema20"] = ema20_15m.tail(50)
    tail_50["sma50"] = sma50_15m.tail(50).bfill()
    bars_payload = package_bars(tail_50)

    return {
        "id": tk,
        "ticker": tk,
        "name": item["name_en"],
        "name_zh": item["name_zh"],
        "region": item["region"],
        "currency": item["currency"],
        "direction": direction,
        "instrumentType": "CBBC" if direction == "BEAR" else ("ETF" if item["instrumentType"] == "ETF" else "STOCK"),
        "sector": item["sector"],
        "strategy": strategy,
        "patternName": pattern_name,
        "patternName_zh": pattern_name_zh,
        "signalTime": now_hkt.strftime("%H:%M HKT"),
        "price": round(price, 2),
        "changePct": round(change_pct, 2),
        "rvol": rvol_d,
        "conviction": conviction,
        "mlWinProb": ml_res["p_win_pct"],
        "expectedRetPct": ml_res["exp_ret_pct"],
        "factors": [
            {"label": "Market Regime & VIX", "score": regime_vix_score},
            {"label": "Stretch / Entry", "score": stretch_score},
            {"label": "Relative Strength", "score": rs_score},
            {"label": "Trend Quality", "score": trend_q_score},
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
        "rsi": rsi14_d,
        "thesis": thesis_en,
        "thesis_zh": thesis_zh,
        "patternType": pattern_type,
        "seed": sum(ord(c) for c in tk),
        "bars": bars_payload,
    }


def detect_watch_radar(
    item: Dict[str, Any],
    df_15m: pd.DataFrame,
    df_1d: pd.DataFrame,
    regime: Dict[str, Any],
    now_hkt: datetime,
) -> Optional[Dict[str, Any]]:
    """Detect near-trigger setups for Watch Radar (display only — never emailed or logged as buy signals)."""
    tk = item["ticker"]
    if tk in INVERSE_TICKERS or tk in BULL_LEV_TICKERS or len(df_1d) < 85:
        return None

    close_15m = df_15m["Close"]
    price = float(close_15m.iloc[-1])
    if price <= 0:
        return None

    df_d = df_1d.copy()
    df_d["Volume"] = df_d["Volume"].fillna(0)
    last_15m_date = df_15m.index[-1].date()
    if df_d.index[-1].date() == last_15m_date:
        df_d.iloc[-1, df_d.columns.get_loc("Close")] = price

    dc = df_d["Close"]
    prev_close = float(dc.iloc[-2]) if len(dc) >= 2 else price
    change_pct = ((price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    ret5 = ((price / float(dc.iloc[-6])) - 1.0) * 100.0 if len(dc) >= 6 else 0.0
    ret20 = ((price / float(dc.iloc[-21])) - 1.0) * 100.0 if len(dc) >= 21 else 0.0
    rs20 = ret20 - float(regime.get("ret20", 0.0))

    ema5_d = float(dc.ewm(span=5, adjust=False).mean().iloc[-1])
    ema10_d = float(dc.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20_d = float(dc.ewm(span=20, adjust=False).mean().iloc[-1])
    sma50_d = float(dc.rolling(50, min_periods=20).mean().iloc[-1])
    sma200_d = float(dc.rolling(200, min_periods=80).mean().iloc[-1])
    atr_d = compute_atr(df_d, 14)
    rsi14_d = compute_rsi(dc, 14)
    rsi2_d = compute_rsi(dc, 2)
    avg_vol_20d = float(df_d["Volume"].iloc[-21:-1].mean()) if len(df_d) >= 21 else float(df_d["Volume"].mean())
    rvol_d = round(min(5.0, float(df_d["Volume"].iloc[-1]) / avg_vol_20d), 2) if avg_vol_20d > 0 else 1.0

    is_cbbc_elig = item["region"] == "HK" and item.get("instrumentType") == "CBBC_ELIGIBLE"
    radar_kind = None
    radar_rank = 0.0
    direction = "LONG"
    pattern_en = pattern_zh = note_en = note_zh = thesis_en = thesis_zh = ""

    # Near Oversold Reversal
    if price >= sma200_d * 0.95 and (rsi14_d <= 40.0 or (rsi2_d <= 18.0 and ret5 <= -3.5)):
        radar_kind = "Near Oversold"
        radar_rank = max(0.0, 42.0 - rsi14_d) + max(0.0, -ret5) * 1.2 + (5.0 if rsi2_d <= 15.0 else 0.0)
        pattern_en = f"Radar: Approaching Oversold (RSI14 {rsi14_d:.0f}, RSI2 {rsi2_d:.0f})"
        pattern_zh = f"雷達觀察：接近超賣反彈區 (RSI14 {rsi14_d:.0f}，RSI2 {rsi2_d:.0f})"
        note_en = f"Stalking Oversold trigger: needs RSI14 <= 34 & 5D <= -4.5% (now {ret5:.1f}%)"
        note_zh = f"等待超賣觸發：需 RSI14 ≤ 34 且 5日跌幅 ≤ -4.5% (目前 {ret5:.1f}%)"
        thesis_en = f"Watch-only radar candidate above 200-SMA ({sma200_d:.2f}). Not yet a full buy signal — wait for final flush before entering."
        thesis_zh = f"純觀察雷達標的（穩守 200 日線 {sma200_d:.2f}），尚未達到正式買入條件，建議靜候最後急跌確認。"

    # Near RS Pullback
    elif price > sma50_d and sma50_d > sma200_d and rs20 >= 4.0 and rsi2_d <= 35.0:
        radar_kind = "Near RS Pullback"
        radar_rank = rs20 * 0.9 + max(0.0, 35.0 - rsi2_d) * 0.4
        pattern_en = f"Radar: RS Leader Pullback Forming (RS +{rs20:.1f}%, RSI2 {rsi2_d:.0f})"
        pattern_zh = f"雷達觀察：強勢股回踩醞釀中 (RS +{rs20:.1f}%，RSI2 {rsi2_d:.0f})"
        note_en = f"Stalking 10-EMA ({ema10_d:.2f}) dip with RSI2 <= 22 (now {rsi2_d:.0f})"
        note_zh = f"等待回踩 10-EMA ({ema10_d:.2f}) 且 RSI2 ≤ 22 (目前 {rsi2_d:.0f})"
        thesis_en = f"Watch-only RS leader outperforming index by +{rs20:.1f}% above 50/200-SMA. Wait for price to kiss 10-EMA before entering."
        thesis_zh = f"純觀察強勢領漲股（跑贏大市 +{rs20:.1f}%），靜候股價回落至 10-EMA 觸發正式信號。"

    # Near HK Bear CBBC
    elif is_cbbc_elig and regime["deep_bear"] and price < sma50_d and ema20_d < sma50_d and rsi2_d >= 70.0 and ret5 >= 1.5:
        radar_kind = "Near Bear CBBC"
        direction = "BEAR"
        radar_rank = (rsi2_d - 65.0) * 0.8 + ret5 * 1.5
        pattern_en = f"Radar: Bear Bounce Heating Up (RSI2 {rsi2_d:.0f}, 5D +{ret5:.1f}%)"
        pattern_zh = f"雷達觀察：弱勢反彈升溫 (RSI2 {rsi2_d:.0f}，5日 +{ret5:.1f}%)"
        note_en = f"Stalking Bear CBBC fade: needs RSI2 >= 82 & 5D >= +3.5%"
        note_zh = f"等待熊證觸發：需 RSI2 ≥ 82 且 5日反彈 ≥ +3.5%"
        thesis_en = "Watch-only bear-market bounce candidate below 50-SMA. Wait for overbought exhaustion (RSI2 >= 82) before Bear CBBC entry."
        thesis_zh = "純觀察熊市弱勢反彈標的（處於 50 日線下方），靜候短線超買 (RSI2 ≥ 82) 觸發正式熊證信號。"

    if not radar_kind:
        return None

    if direction == "BEAR":
        stop_loss = round(min(price * 1.09, max(price * 1.035, price + atr_d * 2.0)), 2)
        risk = max(price * 0.02, stop_loss - price)
        target1 = round(min(ema5_d, price - risk * 1.0), 2)
        target2 = round(price - risk * 2.2, 2)
    else:
        stop_loss = round(max(price * 0.90, min(price * 0.96, price - atr_d * 2.0)), 2)
        risk = max(price * 0.02, price - stop_loss)
        target1 = round(max(ema5_d, price + risk * 1.0), 2)
        target2 = round(price + risk * 2.5, 2)

    ema20_15m = close_15m.ewm(span=20, adjust=False).mean()
    sma50_15m = close_15m.rolling(min(50, len(close_15m))).mean()
    tail_50 = df_15m.tail(50).copy()
    tail_50["ema20"] = ema20_15m.tail(50)
    tail_50["sma50"] = sma50_15m.tail(50).bfill()
    bars_payload = package_bars(tail_50)

    return {
        "id": f"radar-{tk}",
        "ticker": tk,
        "name": item["name_en"],
        "name_zh": item["name_zh"],
        "region": item["region"],
        "currency": item["currency"],
        "direction": direction,
        "instrumentType": "CBBC" if direction == "BEAR" else ("ETF" if item["instrumentType"] == "ETF" else "STOCK"),
        "sector": item["sector"],
        "strategy": "Watch Radar",
        "isRadar": True,
        "_radarRank": round(radar_rank, 2),
        "patternName": pattern_en,
        "patternName_zh": pattern_zh,
        "signalTime": now_hkt.strftime("%H:%M HKT"),
        "price": round(price, 2),
        "changePct": round(change_pct, 2),
        "rvol": rvol_d,
        "conviction": round(min(6.5, max(5.5, 5.5 + radar_rank * 0.03)), 1),
        "factors": [
            {"label": "Market Regime & VIX", "score": 6.5},
            {"label": "Stretch / Entry", "score": round(min(8.5, 5.5 + radar_rank * 0.08), 1)},
            {"label": "Relative Strength", "score": round(min(9.0, max(5.0, 6.8 + rs20 * 0.12)), 1)},
            {"label": "Trend Quality", "score": 7.0 if price >= sma200_d else 5.5},
        ],
        "entryLow": round(price * 0.994, 2),
        "entryHigh": round(price * 1.006, 2),
        "entryNote": note_en,
        "entryNote_zh": note_zh,
        "stopLoss": stop_loss,
        "stopRule": "Reference 2.0x ATR stop once triggered",
        "stopRule_zh": "正式觸發後之參考 2.0 倍 ATR 止損位",
        "target1": target1,
        "target2": target2,
        "exitRule": "Watch only — wait for formal strategy trigger before entering",
        "exitRule_zh": "純雷達觀察 — 請待正式策略觸發後再入場",
        "rsi": rsi14_d,
        "thesis": thesis_en,
        "thesis_zh": thesis_zh,
        "patternType": "pullback",
        "seed": sum(ord(c) for c in tk),
        "bars": bars_payload,
    }


def detect_sell_warning(
    item: Dict[str, Any],
    df_15m: pd.DataFrame,
    df_1d: pd.DataFrame,
    regime: Dict[str, Any],
    now_hkt: datetime,
) -> Optional[Dict[str, Any]]:
    """Detect watchlist-wide heavy-volume technical breakdowns (SELL Warning — dashboard alert)."""
    tk = item["ticker"]
    if tk in INVERSE_TICKERS or tk in BULL_LEV_TICKERS or len(df_1d) < 60:
        return None

    close_15m = df_15m["Close"]
    price = float(close_15m.iloc[-1])
    if price <= 0:
        return None

    df_d = df_1d.copy()
    df_d["Volume"] = df_d["Volume"].fillna(0)
    last_15m_date = df_15m.index[-1].date()
    if df_d.index[-1].date() == last_15m_date:
        df_d.iloc[-1, df_d.columns.get_loc("Close")] = price

    dc = df_d["Close"]
    dl = df_d["Low"]
    dv = df_d["Volume"]
    prev_close = float(dc.iloc[-2]) if len(dc) >= 2 else price
    change_pct = ((price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    ret5 = ((price / float(dc.iloc[-6])) - 1.0) * 100.0 if len(dc) >= 6 else 0.0
    ret20 = ((price / float(dc.iloc[-21])) - 1.0) * 100.0 if len(dc) >= 21 else 0.0
    rs20 = ret20 - float(regime.get("ret20", 0.0))

    ema20_d = float(dc.ewm(span=20, adjust=False).mean().iloc[-1])
    sma50_d = float(dc.rolling(50, min_periods=20).mean().iloc[-1])
    low_20d_prev = float(dl.iloc[-21:-1].min()) if len(dl) >= 21 else float(dl.min())
    atr_d = compute_atr(df_d, 14)
    rsi14_d = compute_rsi(dc, 14)
    avg_vol_20d = float(dv.iloc[-21:-1].mean()) if len(dv) >= 21 else float(dv.mean())
    rvol_d = round(min(5.0, float(dv.iloc[-1]) / avg_vol_20d), 2) if avg_vol_20d > 0 else 1.0

    # Strict early heavy-volume breakdown: below 20-EMA & 50-SMA, red day <= -1.8%, RVOL >= 1.35,
    # breaking 20D low or 5D <= -5%, AND RSI(14) >= 35 (12Y backtest: avoids panic-selling washed-out RSI<30 bottoms)
    if not (
        price < ema20_d
        and price < sma50_d
        and change_pct <= -1.8
        and rvol_d >= 1.35
        and rsi14_d >= 35.0
        and (price <= low_20d_prev * 1.005 or ret5 <= -5.0)
    ):
        return None

    severity = min(9.5, round(6.8 + min(1.5, (-change_pct - 1.5) * 0.25) + min(1.0, (rvol_d - 1.2) * 0.5), 1))
    invalidation_up = round(min(price * 1.08, max(ema20_d, price + atr_d * 1.6)), 2)
    downside_target = round(max(price * 0.85, price - atr_d * 2.2), 2)
    downside_target2 = round(max(price * 0.78, price - atr_d * 3.5), 2)

    ema20_15m = close_15m.ewm(span=20, adjust=False).mean()
    sma50_15m = close_15m.rolling(min(50, len(close_15m))).mean()
    tail_50 = df_15m.tail(50).copy()
    tail_50["ema20"] = ema20_15m.tail(50)
    tail_50["sma50"] = sma50_15m.tail(50).bfill()
    bars_payload = package_bars(tail_50)

    return {
        "id": f"sell-{tk}",
        "ticker": tk,
        "name": item["name_en"],
        "name_zh": item["name_zh"],
        "region": item["region"],
        "currency": item["currency"],
        "direction": "SELL",
        "instrumentType": "ETF" if item["instrumentType"] == "ETF" else "STOCK",
        "sector": item["sector"],
        "strategy": "SELL Warning",
        "isSellWarning": True,
        "_sellRank": round((-change_pct) * rvol_d + max(0.0, -ret5) * 0.5, 2),
        "patternName": f"Heavy-Volume Breakdown ({change_pct:.1f}%, {rvol_d:.1f}x Vol)",
        "patternName_zh": f"放量破位賣出預警 ({change_pct:.1f}%，{rvol_d:.1f} 倍量)",
        "signalTime": now_hkt.strftime("%H:%M HKT"),
        "price": round(price, 2),
        "changePct": round(change_pct, 2),
        "rvol": rvol_d,
        "conviction": severity,
        "factors": [
            {"label": "Market Regime & VIX", "score": 8.5 if regime.get("deep_bear") else 6.5},
            {"label": "Stretch / Entry", "score": round(min(9.5, 6.5 + rvol_d * 0.9), 1)},
            {"label": "Relative Strength", "score": round(min(9.5, max(5.0, 6.5 - rs20 * 0.12)), 1)},
            {"label": "Trend Quality", "score": 8.8},
        ],
        "entryLow": round(price * 0.995, 2),
        "entryHigh": round(price * 1.005, 2),
        "entryNote": f"Broke below 20-EMA ({ema20_d:.2f}) & 50-SMA ({sma50_d:.2f}) — exit/avoid longs",
        "entryNote_zh": f"放量跌穿 20-EMA ({ema20_d:.2f}) 及 50 日線 ({sma50_d:.2f}) — 建議止損或迴避",
        "stopLoss": invalidation_up,
        "stopRule": f"Breakdown only invalidates if price reclaims {invalidation_up:.2f}",
        "stopRule_zh": f"需重新站上 {invalidation_up:.2f} 方解除破位風險",
        "target1": downside_target,
        "target2": downside_target2,
        "exitRule": "If holding long: trim or exit to protect capital; avoid catching falling knife",
        "exitRule_zh": "如仍持有正股建議果斷減倉或止損離場，切勿盲目接飛刀",
        "rsi": rsi14_d,
        "thesis": f"Institutional distribution warning: {change_pct:.1f}% drop on {rvol_d:.1f}x volume (5D {ret5:.1f}%) below 20-EMA & 50-SMA. Protect capital.",
        "thesis_zh": f"機構放量派發破位警告：單日下跌 {change_pct:.1f}% 伴隨 {rvol_d:.1f} 倍量比 (5日 {ret5:.1f}%)，跌穿 20/50 日線，注意風險。",
        "patternType": "triangle",
        "seed": sum(ord(c) for c in tk),
        "bars": bars_payload,
    }


def send_market_warning_email(warnings: List[Dict[str, Any]], cfg: Dict[str, Any], now_hkt: datetime) -> bool:
    """Send urgent Market Correction Early-Warning email.

    Callers gate this with alert_dedupe fingerprints (level change or
    score move >= 10 vs the last emailed warning), not a time cooldown.
    """
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    smtp_email = os.environ.get("SMTP_EMAIL", "").strip()
    smtp_pass = os.environ.get("SMTP_APP_PASSWORD", "").strip()
    to_email = os.environ.get("ALERT_TO_EMAIL", smtp_email).strip()
    if not to_email:
        print("[MACRO EMAIL] Skipped: ALERT_TO_EMAIL / SMTP_EMAIL not set.")
        return False

    top = warnings[0]
    subject = f"[MARKET {top['level']} WARNING] {top['region']} Correction Risk {top['score']}/100 (Breadth {top['breadth50']:.0f}%)"
    rows = "".join(
        f"<tr>"
        f"<td style='padding:10px;border-bottom:1px solid #1e293b;'><strong>{w['region']}</strong></td>"
        f"<td style='padding:10px;border-bottom:1px solid #1e293b;color:{'#f43f5e' if w['level']=='RED' else '#f59e0b'};font-weight:bold;'>{w['level']} ({w['score']}/100)</td>"
        f"<td style='padding:10px;border-bottom:1px solid #1e293b;'>{w['breadth50']:.0f}% &gt; 50-SMA</td>"
        f"<td style='padding:10px;border-bottom:1px solid #1e293b;'>{', '.join(w['reasons_en'])}</td>"
        f"<td style='padding:10px;border-bottom:1px solid #1e293b;'>{w['action_en']}</td>"
        f"</tr>"
        for w in warnings
    )
    dash_link = cfg.get("dashboard_url", "").strip() or "https://trumanlau.github.io/Alpha-Screener/"
    html = f"""
    <div style="font-family:Inter,Arial,sans-serif;background:#0b1120;color:#e2e8f0;padding:24px;border-radius:12px;">
      <h2 style="margin:0 0 8px 0;color:#fb7185;">Market Correction Early-Warning Alert ({now_hkt.strftime('%Y-%m-%d %H:%M HKT')})</h2>
      <p style="margin:0 0 14px 0;color:#94a3b8;font-size:13px;">Broad market trend and watchlist breadth have deteriorated. Review open longs and tighten stops.</p>
      <table style="width:100%;border-collapse:collapse;background:#111827;font-size:13px;">
        <thead><tr style="text-align:left;color:#94a3b8;background:#0f172a;">
          <th style="padding:10px;">Market</th><th style="padding:10px;">Risk Level</th>
          <th style="padding:10px;">Breadth</th><th style="padding:10px;">Triggers</th><th style="padding:10px;">Action</th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
      <p style="margin-top:16px;"><a href="{dash_link}" style="background:#f43f5e;color:#ffffff;padding:10px 18px;border-radius:8px;text-decoration:none;font-weight:bold;">Open Live Alpha Dashboard &rarr;</a></p>
    </div>
    """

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
            print(f"[MACRO EMAIL] Sent via Resend -> {to_email}")
            return True
        except Exception as exc:
            print(f"[MACRO RESEND ERROR] {exc}")

    if not smtp_email or not smtp_pass:
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_email
    msg["To"] = to_email
    msg.attach(MIMEText(html, "html", "utf-8"))
    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(smtp_email, "".join(smtp_pass.split()))
            server.sendmail(smtp_email, [to_email], msg.as_string())
        print(f"[MACRO EMAIL] Sent via Gmail -> {to_email}")
        return True
    except Exception as exc:
        print(f"[MACRO EMAIL ERROR] {exc}")
        return False


RISK_NEWS_KEYWORDS = (
    "fda", "sec ", "probe", "investigation", "offering", "downgrade",
    "lawsuit", "halt", "bankrupt", "guidance cut", "earnings miss", "plunge", "subpoena",
)


def fetch_reddit_buzz() -> Dict[str, Dict[str, Any]]:
    """Fetch Top 100 Reddit stock mention heat from ApeWisdom (free public JSON, 1 call/scan)."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        req = urllib.request.Request(
            "https://apewisdom.io/api/v1.0/filter/all-stocks/page/1",
            headers={"User-Agent": "Mozilla/5.0 (AlphaScreener/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        for row in payload.get("results", []):
            tk = str(row.get("ticker", "")).strip().upper()
            if not tk:
                continue
            rank = int(row.get("rank", 999))
            mentions = int(row.get("mentions", 0) or 0)
            prev = int(row.get("mentions_24h_ago", 0) or 0)
            chg_pct = int(round(((mentions - prev) / prev) * 100)) if prev > 0 else (100 if mentions > 0 else 0)
            out[tk] = {
                "rank": rank,
                "mentions": mentions,
                "mentions_24h_ago": prev,
                "chg_pct": chg_pct,
            }
    except Exception:
        pass
    return out


def fetch_earnings_info(ticker: str, today_d: date) -> Optional[Dict[str, Any]]:
    """Fetch next earnings date via yfinance calendar (works on both US & HK tickers)."""
    try:
        cal = yf.Ticker(ticker).calendar
        if not isinstance(cal, dict):
            return None
        raw_dates = cal.get("Earnings Date")
        if raw_dates is None:
            return None
        if not isinstance(raw_dates, list):
            raw_dates = [raw_dates]
        parsed: List[date] = []
        for item in raw_dates:
            if isinstance(item, datetime):
                parsed.append(item.date())
            elif isinstance(item, date):
                parsed.append(item)
            elif isinstance(item, str):
                try:
                    parsed.append(datetime.fromisoformat(item[:10]).date())
                except Exception:
                    pass
        future = sorted([d for d in parsed if (d - today_d).days >= 0])
        if not future:
            return None
        nxt = future[0]
        days = int((nxt - today_d).days)
        return {
            "date": nxt.isoformat(),
            "days": days,
            "is_risk": bool(0 <= days <= 5),
        }
    except Exception:
        return None


def fetch_stock_news(ticker: str, name_en: str, region: str) -> List[Dict[str, Any]]:
    """Fetch top 2 latest headlines via Google News RSS (free, no API key, fail-safe)."""
    try:
        query = f"{name_en} {ticker} stock" if region == "HK" else f"{ticker} stock"
        url = (
            "https://news.google.com/rss/search?"
            f"q={urllib.parse.quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (AlphaScreener/1.0)"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw_xml = resp.read()
        root = ET.fromstring(raw_xml)
        items: List[Dict[str, Any]] = []
        for el in root.findall(".//item")[:2]:
            full_title = (el.findtext("title") or "").strip()
            link = (el.findtext("link") or "").strip()
            source = ""
            if " - " in full_title:
                title_part, source = full_title.rsplit(" - ", 1)
            else:
                title_part = full_title
            low_t = title_part.lower()
            risk_flag = any(kw in low_t for kw in RISK_NEWS_KEYWORDS)
            if title_part:
                items.append({
                    "title": title_part[:130],
                    "source": source[:40],
                    "link": link,
                    "risk_flag": risk_flag,
                })
        return items
    except Exception:
        return []


def enrich_signals_context(
    signals: List[Dict[str, Any]],
    top_sells: List[Dict[str, Any]],
    watch_radar: List[Dict[str, Any]],
    now_hkt: datetime,
) -> None:
    """Attach Earnings Bomb Shield (-0.8 on Buy <=5d), Google News RSS, and ApeWisdom Reddit Buzz."""
    all_items = signals + top_sells + watch_radar
    if not all_items:
        return

    reddit_map = fetch_reddit_buzz()
    today_d = now_hkt.date()
    unique_meta = {s["ticker"]: (s.get("name", s["ticker"]), s.get("region", "US")) for s in all_items}

    earnings_map: Dict[str, Optional[Dict[str, Any]]] = {}
    news_map: Dict[str, List[Dict[str, Any]]] = {}

    def _worker(tk_meta):
        tk, (nm, reg) = tk_meta
        return tk, fetch_earnings_info(tk, today_d), fetch_stock_news(tk, nm, reg)

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for tk, er, nw in pool.map(_worker, list(unique_meta.items())):
                earnings_map[tk] = er
                news_map[tk] = nw
    except Exception:
        pass

    er_shielded = 0
    for s in all_items:
        tk = s["ticker"]
        if s.get("region") == "US" and tk in reddit_map:
            s["reddit_buzz"] = reddit_map[tk]
        if earnings_map.get(tk):
            s["earnings"] = earnings_map[tk]
        if news_map.get(tk):
            s["news"] = news_map[tk]

    # Option B: Auto Earnings Bomb Shield (-0.8 conviction on Buy setups within <= 5 days of earnings)
    for s in signals:
        er = s.get("earnings")
        if er and er.get("is_risk") and s.get("direction") != "BEAR":
            s["earningsRisk"] = True
            s["conviction"] = round(max(1.0, float(s["conviction"]) - 0.8), 1)
            er_shielded += 1

    if er_shielded:
        signals.sort(key=lambda x: x["conviction"], reverse=True)

    print(
        f"[{now_hkt.strftime('%H:%M HKT')}] Context enriched -> "
        f"{len(unique_meta)} tickers | Reddit buzz matched: {sum(1 for s in all_items if s.get('reddit_buzz'))} | "
        f"Earnings Shield (-0.8) applied: {er_shielded}"
    )


def record_signal_history(signals: List[Dict[str, Any]], now_hkt: datetime) -> None:
    """Append unique daily signals to data/signal_history.json for weekly ML outcome grading."""
    hist_path = DATA_DIR / "signal_history.json"
    history: List[Dict[str, Any]] = load_json(hist_path, [])
    today_str = now_hkt.strftime("%Y-%m-%d")
    seen = {(h.get("date"), h.get("ticker"), h.get("strategy")) for h in history}

    added = False
    for s in signals:
        key = (today_str, s["ticker"], s["strategy"])
        if key in seen:
            continue
        seen.add(key)
        history.append({
            "date": today_str,
            "ticker": s["ticker"],
            "region": s["region"],
            "strategy": s["strategy"],
            "direction": s.get("direction", "LONG"),
            "price": s["price"],
            "stopLoss": s["stopLoss"],
            "target1": s["target1"],
            "conviction": s["conviction"],
            "mlWinProb": s.get("mlWinProb"),
            "graded": False,
        })
        added = True

    if added:
        save_json(hist_path, history[-500:])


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
    action_tag = "BEAR CBBC ALERT" if top.get("direction") == "BEAR" else "ALPHA BUY ALERT"
    subject = (
        f"[{action_tag}] {top['ticker']} ({top['conviction']}/10, ML {top.get('mlWinProb', 0):.0f}%) — {top['strategy']} (+{len(signals_to_alert)-1} more)"
        if len(signals_to_alert) > 1
        else f"[{action_tag}] {top['ticker']} ({top['conviction']}/10, ML {top.get('mlWinProb', 0):.0f}%) — {top['strategy']}"
    )

    rows_html = []
    for s in signals_to_alert:
        sym = "$" if s["currency"] == "USD" else "HK$"
        sl_pct = ((s["stopLoss"] - s["price"]) / s["price"]) * 100.0
        risk = max(0.01, abs(s["price"] - s["stopLoss"]))
        reward = max(0.01, abs(s["target1"] - s["price"]))
        rr = reward / risk
        er = s.get("earnings")
        rb = s.get("reddit_buzz")
        tags = []
        if er and er.get("is_risk"):
            tags.append(f'<span style="color:#fb7185;font-weight:bold;">&#128163; ER in {er["days"]}d ({er["date"]})</span>')
        elif er and er.get("days", 99) <= 21:
            tags.append(f'<span style="color:#94a3b8;">ER {er["days"]}d</span>')
        if rb and rb.get("rank", 999) <= 50:
            tags.append(f'<span style="color:#fbbf24;">&#128293; Reddit #{rb["rank"]} ({rb["chg_pct"]:+d}%)</span>')
        tags_html = f'<br><span style="font-size:11px;">{" &bull; ".join(tags)}</span>' if tags else ""
        rows_html.append(
            f"""
            <tr>
              <td style="padding:10px;border-bottom:1px solid #1e293b;"><strong>{s['ticker']}</strong><br><span style="color:#94a3b8;font-size:12px;">{s['name']} / {s['name_zh']}</span>{tags_html}</td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;">{s['strategy']}</td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;font-weight:bold;color:#10b981;">{s['conviction']}/10<br><span style="color:#94a3b8;font-size:11px;">ML {s.get('mlWinProb', 0):.0f}% P(Win)</span></td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;">{sym}{s['price']:.2f} ({s['rvol']:.1f}x Vol)</td>
              <td style="padding:10px;border-bottom:1px solid #1e293b;color:#f43f5e;">{sym}{s['stopLoss']:.2f} ({sl_pct:+.1f}%)</td>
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
      <h2 style="margin:0 0 6px 0;color:#ffffff;">HK &amp; US Alpha Screener — Option C ML Signal Alert</h2>
      <p style="margin:0 0 16px 0;color:#94a3b8;font-size:13px;">Scan Time: {now_hkt.strftime('%Y-%m-%d %H:%M HKT')} &bull; 20% NAV Max Buy Cap: <strong>HK${max_buy_hkd:,.0f}</strong></p>
      <table style="width:100%;border-collapse:collapse;background:#111827;border-radius:8px;font-size:13px;">
        <thead>
          <tr style="text-align:left;color:#94a3b8;background:#0f172a;">
            <th style="padding:10px;">Ticker</th>
            <th style="padding:10px;">Strategy</th>
            <th style="padding:10px;">ML Conviction</th>
            <th style="padding:10px;">Price / Vol</th>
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
    ml_model = load_json(DATA_DIR / "ml_model.json", None)

    if force_region:
        active_regions = ["HK", "US"] if force_region.upper() == "ALL" else [force_region.upper()]
    else:
        active_regions = detect_active_regions(now_hkt)

    if not active_regions:
        print(f"[{now_hkt.strftime('%H:%M HKT')}] Both HKEX and US regular markets are closed. Skipping scan.")
        return

    targets = [w for w in watchlist if w["region"] in active_regions and w["ticker"] not in INVERSE_TICKERS and w["ticker"] not in BULL_LEV_TICKERS]
    tickers = [w["ticker"] for w in targets]
    bench_tickers = ["SPY", "^HSI", "^VIX", "^VIX3M", "HYG", "IEF"]
    daily_tickers = list(dict.fromkeys(tickers + bench_tickers))

    print(f"[{now_hkt.strftime('%H:%M HKT')}] Scanning {len(tickers)} tickers in regions={active_regions} (Option C + ML)...")

    raw_15m = yf.download(tickers, period="5d", interval="15m", group_by="ticker", threads=True, progress=False)
    raw_1d = yf.download(daily_tickers, period="1y", interval="1d", group_by="ticker", threads=True, progress=False)
    single_15m = len(tickers) == 1
    single_1d = len(daily_tickers) == 1

    # Compute live market regimes + VIX + 2 Proven Leading Indicators
    df_spy = extract_ticker_df(raw_1d, "SPY", single_1d)
    df_hsi = extract_ticker_df(raw_1d, "^HSI", single_1d)
    df_vix = extract_ticker_df(raw_1d, "^VIX", single_1d)
    df_vix3m = extract_ticker_df(raw_1d, "^VIX3M", single_1d)
    df_hyg = extract_ticker_df(raw_1d, "HYG", single_1d)
    df_ief = extract_ticker_df(raw_1d, "IEF", single_1d)
    vix_val = round(float(df_vix["Close"].iloc[-1]), 2) if df_vix is not None and not df_vix.empty else 20.0

    regimes = {
        "US": compute_benchmark_regime(df_spy),
        "HK": compute_benchmark_regime(df_hsi),
    }
    rule16 = compute_rule_of_16(df_spy, df_vix)
    leading = compute_leading_indicators(df_vix, df_vix3m, df_hyg, df_ief)
    print(
        f"[{now_hkt.strftime('%H:%M HKT')}] Regimes -> US: {regimes['US']['label']} (20D {regimes['US']['ret20']:+.1f}%) | "
        f"HK: {regimes['HK']['label']} (20D {regimes['HK']['ret20']:+.1f}%) | VIX: {vix_val} | "
        f"Rule16: {rule16['state']} ({rule16['spy_ret1_pct']:+.1f}% = {abs(rule16['z_sigma']):.1f}x exp) | "
        f"Leading: {leading['level']} (VIX/3M {leading['vix_ratio']:.2f}, Credit10D {leading['credit_ret10_pct']:+.1f}%)"
    )

    signals: List[Dict[str, Any]] = []
    radar_candidates: List[Dict[str, Any]] = []
    sell_warnings: List[Dict[str, Any]] = []
    breadth_stats: Dict[str, List[int]] = {"US": [0, 0], "HK": [0, 0]}  # [above_50sma, total]

    leading_stressed = leading.get("level") in ("AMBER", "RED")
    if leading_stressed:
        print(f"[{now_hkt.strftime('%H:%M HKT')}] Leading Momentum Shield ACTIVE ({leading['level']}) — pausing new momentum longs; keeping Oversold Reversal & HK Bear CBBC.")

    fetched_count = 0
    observed_prices: Dict[str, float] = {}
    for item in targets:
        tk = item["ticker"]
        df_15m = extract_ticker_df(raw_15m, tk, single_15m)
        df_1d = extract_ticker_df(raw_1d, tk, single_1d)
        if df_15m is None or df_1d is None:
            continue
        fetched_count += 1
        try:
            observed_price = float(df_15m["Close"].iloc[-1])
            if observed_price > 0:
                observed_prices[tk] = observed_price
        except Exception:
            pass

        # Track live regional breadth (% of watchlist stocks > 50-SMA)
        if len(df_1d) >= 50:
            reg_k = item["region"]
            p_live = float(df_15m["Close"].iloc[-1])
            s50_val = float(df_1d["Close"].rolling(50).mean().iloc[-1])
            breadth_stats[reg_k][1] += 1
            if p_live > s50_val:
                breadth_stats[reg_k][0] += 1

        res = analyze_ticker(
            item, df_15m, df_1d, regimes[item["region"]], vix_val, ml_model, now_hkt,
            leading_stressed=leading_stressed, leading=leading,
        )
        if res:
            signals.append(res)
        else:
            sell_w = detect_sell_warning(item, df_15m, df_1d, regimes[item["region"]], now_hkt)
            if sell_w:
                sell_warnings.append(sell_w)
            else:
                rad = detect_watch_radar(item, df_15m, df_1d, regimes[item["region"]], now_hkt)
                if rad:
                    radar_candidates.append(rad)

    # Preserve other region's previous risk metrics if only one market is active
    existing_payload = load_json(DATA_DIR / "signals.json", {})
    prev_market_risk = existing_payload.get("market_risk", {}) if isinstance(existing_payload, dict) else {}
    market_risk: Dict[str, Any] = {}
    for reg_k in ("US", "HK"):
        shock_z = float(rule16["z_sigma"]) if reg_k == "US" else 0.0
        lead_arg = leading if reg_k == "US" else None
        if reg_k in active_regions and breadth_stats[reg_k][1] > 0:
            b_pct = (breadth_stats[reg_k][0] / breadth_stats[reg_k][1]) * 100.0
            market_risk[reg_k] = compute_market_risk(
                regimes[reg_k], b_pct, reg_k, vix_val, vol_shock_z=shock_z, leading=lead_arg
            )
        elif reg_k in prev_market_risk:
            market_risk[reg_k] = prev_market_risk[reg_k]
        else:
            market_risk[reg_k] = compute_market_risk(
                regimes[reg_k], 50.0, reg_k, vix_val, vol_shock_z=shock_z, leading=lead_arg
            )

    print(
        f"[{now_hkt.strftime('%H:%M HKT')}] Correction Risk -> "
        f"US: {market_risk['US']['level']} {market_risk['US']['score']}/100 (Breadth {market_risk['US']['breadth50']:.0f}%) | "
        f"HK: {market_risk['HK']['level']} {market_risk['HK']['score']}/100 (Breadth {market_risk['HK']['breadth50']:.0f}%)"
    )

    signals.sort(key=lambda x: x["conviction"], reverse=True)
    max_out = int(cfg.get("max_signals_output", 25))
    signals = signals[:max_out]

    # Top 6 Watchlist-Wide SELL Warnings (dashboard only — never mixed into ML training or buy email spam!)
    sell_warnings.sort(key=lambda x: x.get("_sellRank", 0), reverse=True)
    top_sells = []
    for sw in sell_warnings[:6]:
        sw.pop("_sellRank", None)
        top_sells.append(sw)

    # Top 6 Watch Radar near-trigger setups (display only — never emailed or graded!)
    radar_candidates.sort(key=lambda x: x.get("_radarRank", 0), reverse=True)
    watch_radar = []
    for r in radar_candidates[:6]:
        r.pop("_radarRank", None)
        watch_radar.append(r)

    # Enrich final displayed signals with Earnings Bomb Shield (-0.8 <=5d), Google News RSS, and Reddit Buzz
    enrich_signals_context(signals, top_sells, watch_radar, now_hkt)

    # Log real Option C signals to signal_history.json for weekly ML grading loop
    if signals:
        record_signal_history(signals, now_hkt)

    # Persistent lifecycle: fresh signals open/update records, while the
    # price map for every fetched ticker lets disappeared signals reach a
    # recorded stop, target, expiry or confirmed data-dropout outcome.
    # Watch Radar stays display-only, matching its existing treatment.
    lifecycle_path = DATA_DIR / "signal_lifecycle.json"
    lifecycle_state = load_json(lifecycle_path, None)
    try:
        lifecycle_state = update_lifecycle(
            lifecycle_state,
            signals + top_sells,
            observed_prices,
            active_regions,
            now_hkt,
        )
        save_json(lifecycle_path, lifecycle_state)
    except Exception as exc:
        # Recording must never take the live scan down with it.
        print(f"[lifecycle] Update failed, keeping prior state: {exc}")
        if not isinstance(lifecycle_state, dict):
            lifecycle_state = empty_state()

    # Fingerprint de-duplication for BUY email alerts & Market Correction
    # Warning emails (alert_dedupe.py): an alert is emailed only when it is
    # new or materially changed versus the last *emailed* fingerprint — no
    # more time-based re-sends. A section's new state is committed only when
    # its send succeeds (or when there was nothing to send, so pruning still
    # persists); a failed send keeps the old state and retries next run.
    dedupe_path = DATA_DIR / "email_alert_state.json"
    min_conv = float(cfg.get("min_conviction_alert", 8.0))
    if dedupe_path.exists():
        dedupe_state = load_json(dedupe_path, alert_dedupe.empty_state())
        if not isinstance(dedupe_state, dict):
            dedupe_state = alert_dedupe.empty_state()
    else:
        # First run after deployment: seed from the previous signals.json so
        # the standing alert list is not re-emailed as if it were new.
        dedupe_state = alert_dedupe.seed_state(existing_payload, min_conv)
    dedupe_dirty = False

    macro_to_email, new_macro = alert_dedupe.plan_macro_warnings(
        dedupe_state, market_risk, active_regions
    )
    if macro_to_email:
        if send_market_warning_email(macro_to_email, cfg, now_hkt):
            dedupe_state["macro"] = new_macro
            dedupe_dirty = True
    else:
        dedupe_state["macro"] = new_macro
        dedupe_dirty = True

    to_alert, new_buy = alert_dedupe.plan_buy_alerts(
        dedupe_state, signals, min_conv, active_regions
    )
    if to_alert:
        if send_email_alert(to_alert, cfg, now_hkt):
            dedupe_state["buy"] = new_buy
            dedupe_dirty = True
    else:
        dedupe_state["buy"] = new_buy
        dedupe_dirty = True

    if dedupe_dirty:
        save_json(dedupe_path, dedupe_state)

    # Preserve the other market's latest signals (Option C + SELL Warning + Watch Radar)
    valid_strats = {"Oversold Reversal", "RS Pullback", "BB Squeeze", "20D Trend", "HK Bear CBBC"}
    prev_signals = existing_payload.get("signals", []) if isinstance(existing_payload, dict) else []
    kept_other_market = [
        s for s in prev_signals
        if s.get("region") not in active_regions and s.get("strategy") in valid_strats
    ]
    kept_other_sells = [
        s for s in prev_signals
        if s.get("region") not in active_regions and s.get("strategy") == "SELL Warning"
    ]
    kept_other_radar = [
        s for s in prev_signals
        if s.get("region") not in active_regions and s.get("strategy") == "Watch Radar"
    ]
    def _dedup_sigs(lst: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen_ids = set()
        out = []
        for x in lst:
            sid = str(x.get("id") or f"{x.get('ticker')}-{x.get('strategy')}")
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            out.append(x)
        return out

    merged_real = _dedup_sigs(signals + kept_other_market)
    merged_real.sort(key=lambda x: x.get("conviction", 0), reverse=True)
    merged_sells = _dedup_sigs(top_sells + kept_other_sells)[:6]
    merged_radar = _dedup_sigs(watch_radar + kept_other_radar)[:6]
    merged_signals = _dedup_sigs((merged_real[:max_out]) + merged_sells + merged_radar)

    # Options-flow second evidence, attached after selection so it cannot
    # change strategies, scoring, sorting, or alerts. The daily whale job
    # commits data/whale_flow.json after each US close; a missing, corrupt,
    # or stale file yields NO_OPINION and the scan continues normally.
    whale_flow_meta = WhaleFlowEvidence.load(DATA_DIR / "whale_flow.json").attach(
        merged_signals, now_hkt)

    # Preserve personal exit alerts injected by exit_monitor.py
    prev_alerts = existing_payload.get("recent_alerts", []) if isinstance(existing_payload, dict) else []
    personal_exit_alerts = [a for a in prev_alerts if str(a.get("id", "")).startswith("exit-")][:6]
    live_buy_alerts = [
        {
            "id": f"live-{s['ticker']}-{now_hkt.strftime('%H%M')}",
            "time": s["signalTime"],
            "ticker": s["ticker"],
            "strategy": s["strategy"],
            "conviction": s["conviction"],
            "price": f"{'$' if s['currency']=='USD' else 'HK$'}{s['price']:.2f}",
            "stop": f"{'$' if s['currency']=='USD' else 'HK$'}{s['stopLoss']:.2f}",
            "target": f"{'$' if s['currency']=='USD' else 'HK$'}{s['target1']:.2f}",
            "channel": "Email + Live Dashboard",
            "unread": True,
        }
        for s in merged_real
        if s.get("conviction", 0) >= min_conv
    ][:10]

    # Save live signals.json for GitHub Pages / local dashboard
    payload = {
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "active_regions": active_regions,
        "scanned_count": len(tickers),
        "fetched_count": fetched_count,
        "market_regime": {
            "US": regimes["US"]["label"],
            "HK": regimes["HK"]["label"],
            "vix": vix_val,
        },
        "market_risk": market_risk,
        "rule_of_16": rule16,
        "leading_indicators": leading,
        "ml_info": {
            "version": ml_model.get("version") if ml_model else "fallback",
            "trained_at_hkt": ml_model.get("trained_at_hkt") if ml_model else "",
            "oos_pf": ml_model.get("oos_metrics", {}).get("oos_pf") if ml_model else None,
            "oos_top_pf": ml_model.get("oos_metrics", {}).get("oos_top_pf") if ml_model else None,
        },
        "signals": merged_signals,
        "recent_alerts": (personal_exit_alerts + live_buy_alerts)[:14],
        "signal_lifecycle": lifecycle_payload(lifecycle_state),
        "whale_flow_meta": whale_flow_meta,
    }
    save_json(DATA_DIR / "signals.json", payload)
    print(f"[{now_hkt.strftime('%H:%M HKT')}] Done. Found {len(signals)} Option C setups ({len(to_alert)} new >= {min_conv}/10), {len(top_sells)} SELL Warnings, {len(watch_radar)} Watch Radar.")

    # Daily macro risk panels (data/risk_panels.json): refreshed at the tail
    # of the scan so the file rides along with the scan's data/ commit — no
    # separate workflow step needed. risk_panels.main() keeps its own
    # same-NY-day guard, so repeat scans skip in near-zero time. Its argparse
    # would choke on the scanner's argv, so argv is parked for the call. Any
    # failure — including SystemExit from that parser — is logged and
    # swallowed: this hook must never fail or slow the scan itself.
    try:
        import risk_panels

        _scanner_argv, sys.argv = sys.argv, ["risk_panels"]
        try:
            risk_panels.main()
        finally:
            sys.argv = _scanner_argv
    except (Exception, SystemExit) as exc:
        print(f"[WARN] risk_panels refresh skipped: {exc}")

    # Market headlines (data/headlines.json) for the dashboard band's
    # news box: same fail-safe tail pattern as risk_panels — SEC EDGAR
    # filings for watched US tickers plus CNBC / RTHK RSS, relevance
    # ordered, last-good carried over when every source fails. Any
    # failure is logged and swallowed so the scan never breaks.
    try:
        import news_fetch

        _scanner_argv, sys.argv = sys.argv, ["news_fetch"]
        try:
            news_fetch.main()
        finally:
            sys.argv = _scanner_argv
    except (Exception, SystemExit) as exc:
        print(f"[WARN] news_fetch refresh skipped: {exc}")

    # Full daily history files (data/history/<ticker>.json): same
    # fail-safe tail pattern as risk_panels — the files ride along with
    # the scan's data/ commit, history_files.main() keeps its own
    # per-ticker same-NY-day guard (new tickers always generate), and
    # any failure is logged and swallowed so the scan never breaks.
    try:
        import history_files

        _scanner_argv, sys.argv = sys.argv, ["history_files"]
        try:
            history_files.main()
        finally:
            sys.argv = _scanner_argv
    except (Exception, SystemExit) as exc:
        print(f"[WARN] history refresh skipped: {exc}")

    # Intraday history files (data/history_intraday/<ticker>.json): 60
    # days of real 5m/15m/1H bars for the dashboard's intraday views.
    # Same fail-safe tail pattern; unlike the daily files there is NO
    # same-day guard — intraday data goes stale within minutes, so every
    # scan refreshes the signal tickers, and any failure is logged and
    # swallowed so the scan never breaks.
    try:
        import history_intraday

        _scanner_argv, sys.argv = sys.argv, ["history_intraday"]
        try:
            history_intraday.main()
        finally:
            sys.argv = _scanner_argv
    except (Exception, SystemExit) as exc:
        print(f"[WARN] intraday history refresh skipped: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="HK & US Alpha Screener Live Scanner (Option C + ML)")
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
