#!/usr/bin/env python3
"""
Alpha Options Lab — Live US Options Chain Analytics & 8-Strategy Defined-Risk Engine
Computes institutional metrics from free Yahoo Finance US option chains (0 API cost, 0 tokens):
  1. Gamma Exposure (GEX): Call Wall, Put Wall, Zero-Gamma Flip & cumulative profile
  2. Max Pain: U-shaped expiration payout valley across strikes
  3. OI & Volume Distribution: butterfly strike histogram + ITM/OTM summary & P/C ratio
  4. Volatility Analysis: ATM IV vs 30D Realized HV, IV/HV ratio, Volatility Smile (Skew),
     Term Structure, and persistent daily IV history (data/iv_history.json)
  5. ±1σ (68.27%) Probability Cone across upcoming expiries

Recommends strictly 100% Defined-Risk strategies across 4 market archetypes (8 models):
  - Bullish:  Bull Put Spread, Bull Call Spread, Long Call
  - Bearish:  Bear Put Spread, Bear Call Spread, Long Put
  - Neutral:  Iron Condor
  - Breakout: Long Strangle (BB Squeeze + cheap IV)

Output: data/options_ideas.json
"""

from __future__ import annotations

import json
import math
import os
import warnings
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SIGNALS_PATH = DATA_DIR / "signals.json"
FACTORS_PATH = DATA_DIR / "factors.json"
IV_HISTORY_PATH = DATA_DIR / "iv_history.json"
OUTPUT_PATH = DATA_DIR / "options_ideas.json"
GEX_LEVELS_PATH = DATA_DIR / "gex_levels.json"

HKT = pytz.timezone("Asia/Hong_Kong")
NY = pytz.timezone("America/New_York")
RISK_FREE_RATE = 0.042

# Core liquid US benchmarks + bellwethers to ensure diverse 4-archetype coverage even in quiet regimes
CORE_BENCHMARKS = [
    ("SPY", "SPDR S&P 500 ETF", "標普 500 ETF", True),
    ("QQQ", "Invesco QQQ Trust", "納指 100 ETF", True),
    ("IWM", "iShares Russell 2000 ETF", "羅素 2000 ETF", True),
]
LIQUID_FALLBACK_STOCKS = [
    ("NVDA", "Nvidia Corp", "輝達"),
    ("AAPL", "Apple Inc", "蘋果"),
    ("MSFT", "Microsoft Corp", "微軟"),
    ("META", "Meta Platforms", "Meta 臉書"),
    ("TSLA", "Tesla Inc", "特斯拉"),
    ("AMZN", "Amazon.com Inc", "亞馬遜"),
    ("MA", "Mastercard Inc", "萬事達卡"),
    ("V", "Visa Inc", "Visa 維薩"),
    ("PLTR", "Palantir Tech", "Palantir"),
    ("AMD", "AMD", "超微半導體"),
    ("OXY", "Occidental Petroleum", "西方石油"),
    ("XOM", "Exxon Mobil", "埃克森美孚"),
]
INVERSE_OR_SKIP = {"SQQQ", "SPXU", "SH", "SDOW", "QID", "TZA", "SOXS", "UVXY", "VXX"}


# =============================================================================
# 1. CLOSED-FORM BLACK-SCHOLES & GREEKS (FAST, EXACT, ZERO SCIPY REQUIREMENT)
# =============================================================================
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_price(S: float, K: float, T: float, r: float, sigma: float, opt_type: str) -> float:
    if T <= 1e-6 or sigma <= 1e-6:
        return max(0.0, S - K) if opt_type == "call" else max(0.0, K - S)
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if opt_type == "call":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, opt_type: str) -> Tuple[float, float]:
    """Returns (delta, gamma)."""
    if T <= 1e-6 or sigma <= 1e-6 or S <= 0 or K <= 0:
        d = (1.0 if S > K else 0.0) if opt_type == "call" else (-1.0 if S < K else 0.0)
        return d, 0.0
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    delta = norm_cdf(d1) if opt_type == "call" else norm_cdf(d1) - 1.0
    gamma = norm_pdf(d1) / (S * sigma * sqrt_t)
    return delta, gamma


def implied_vol_bisect(price: float, S: float, K: float, T: float, r: float, opt_type: str) -> Optional[float]:
    if price <= 0 or T <= 1e-5 or S <= 0 or K <= 0:
        return None
    intrinsic = max(0.0, S - K) if opt_type == "call" else max(0.0, K - S)
    if price <= intrinsic + 1e-4:
        return None
    lo, hi = 0.04, 3.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        val = bs_price(S, K, T, r, mid, opt_type)
        if val > price:
            hi = mid
        else:
            lo = mid
    iv = 0.5 * (lo + hi)
    return iv if 0.05 <= iv <= 2.8 else None


def prob_above(S: float, target: float, T: float, sigma: float, r: float = RISK_FREE_RATE) -> float:
    if target <= 0:
        return 1.0
    if T <= 1e-6 or sigma <= 1e-6:
        return 1.0 if S > target else 0.0
    d2 = (math.log(S / target) + (r - 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return norm_cdf(d2)


# =============================================================================
# 2. DATA LOADING & HISTORY HELPERS
# =============================================================================
def load_json_safe(path: Path) -> Dict[str, Any]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def save_iv_history(iv_hist: Dict[str, List[Dict[str, Any]]]) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        IV_HISTORY_PATH.write_text(json.dumps(iv_hist, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[warn] Could not save iv_history.json: {e}")


def get_earnings_days(tk: yf.Ticker, is_etf: bool) -> Tuple[Optional[int], str, str, bool]:
    if is_etf:
        return None, "ETF — No Earnings Risk", "ETF 無財報風險", True
    try:
        cal = tk.calendar
        er_dt = None
        if isinstance(cal, dict):
            vals = cal.get("Earnings Date")
            if isinstance(vals, (list, tuple)) and vals:
                er_dt = vals[0]
            elif vals is not None:
                er_dt = vals
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                er_dt = cal.loc["Earnings Date"].iloc[0]
            elif "Earnings Date" in cal.columns:
                er_dt = cal["Earnings Date"].iloc[0]
        if er_dt is not None:
            if isinstance(er_dt, datetime):
                d = er_dt.date()
            elif isinstance(er_dt, date):
                d = er_dt
            else:
                d = pd.to_datetime(er_dt).date()
            days = (d - date.today()).days
            if days < 0:
                return None, "Earnings recently passed", "剛過財報期 ✓", True
            safe = days > 5
            if safe:
                return days, f"Earnings in {days}d ✓", f"距財報 {days} 天 ✓", True
            return days, f"⚠ Earnings in {days}d!", f"⚠ 距財報僅 {days} 天！", False
    except Exception:
        pass
    return None, "Earnings > 14d (Est.)", "無近期財報 ✓", True


# =============================================================================
# 3. CHAIN CLEANING & INSTITUTIONAL ANALYTICS COMPUTATION
# =============================================================================
def clean_chain_side(df: pd.DataFrame, S: float, T: float, opt_type: str, fallback_iv: float) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for col in ["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["openInterest"] = out["openInterest"].fillna(0.0).clip(lower=0.0)
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    out["bid"] = out["bid"].fillna(0.0).clip(lower=0.0)
    out["ask"] = out["ask"].fillna(0.0).clip(lower=0.0)
    out["lastPrice"] = out["lastPrice"].fillna(0.0).clip(lower=0.0)

    # Compute clean mid price (handles after-hours bid/ask == 0 gracefully!)
    mids = []
    quotes_live = []
    for _, row in out.iterrows():
        b, a, lp = float(row["bid"]), float(row["ask"]), float(row["lastPrice"])
        if b > 0 and a > 0 and a >= b:
            m = 0.5 * (b + a)
            spread_pct = (a - b) / max(m, 0.01)
            if spread_pct <= 0.55:
                mids.append(m)
                quotes_live.append(True)
                continue
        if lp > 0:
            mids.append(lp)
            quotes_live.append(False)
        elif a > 0:
            mids.append(a * 0.5)
            quotes_live.append(False)
        else:
            mids.append(0.0)
            quotes_live.append(False)
    out["mid"] = mids
    out["hasLiveBidAsk"] = quotes_live
    min_prem = max(0.05, S * 0.0015)
    out = out[out["mid"] >= min_prem].copy()
    if out.empty:
        return out

    # Clean IV: trust Yahoo IV when in sane band, otherwise invert BS from mid or use fallback_iv
    ivs, deltas, gammas = [], [], []
    for _, row in out.iterrows():
        k = float(row["strike"])
        m = float(row["mid"])
        raw_iv = float(row["impliedVolatility"]) if pd.notna(row["impliedVolatility"]) else 0.0
        if 0.06 <= raw_iv <= 2.50:
            iv = raw_iv
        else:
            inv = implied_vol_bisect(m, S, k, T, RISK_FREE_RATE, opt_type)
            iv = inv if inv is not None else fallback_iv
        d, g = bs_greeks(S, k, T, RISK_FREE_RATE, iv, opt_type)
        ivs.append(iv)
        deltas.append(d)
        gammas.append(g)

    out["iv"] = ivs
    out["delta"] = deltas
    out["gamma"] = gammas
    return out.sort_values("strike").reset_index(drop=True)


def pick_target_expiry(expiries: Tuple[str, ...]) -> Tuple[Optional[str], int, List[Tuple[str, int]]]:
    today = date.today()
    parsed: List[Tuple[str, int]] = []
    for e in expiries:
        try:
            d = datetime.strptime(e, "%Y-%m-%d").date()
            dte = (d - today).days
            if dte >= 1:
                parsed.append((e, dte))
        except Exception:
            continue
    if not parsed:
        return None, 0, []

    # Ideal swing window: 21-55 DTE (closest to 34 DTE, preferring standard monthly 3rd-Friday)
    in_band = [p for p in parsed if 21 <= p[1] <= 55]
    if in_band:
        # Score by distance to 35 DTE, slight bonus for 3rd Friday (day 15..21)
        def score_exp(item: Tuple[str, int]) -> float:
            e_str, dte = item
            day_num = int(e_str.split("-")[2])
            monthly_bonus = -5.0 if 15 <= day_num <= 21 else 0.0
            return abs(dte - 35) + monthly_bonus
        best = min(in_band, key=score_exp)
        return best[0], best[1], parsed

    # Fallback: 12-75 DTE
    wider = [p for p in parsed if 12 <= p[1] <= 75]
    if wider:
        best = min(wider, key=lambda x: abs(x[1] - 35))
        return best[0], best[1], parsed

    return parsed[0][0], parsed[0][1], parsed


def compute_analytics(
    S: float,
    dte: int,
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    hv30: float,
    hv_series: List[Dict[str, Any]],
    term_structure: List[Dict[str, Any]],
    iv_hist_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    T = max(dte, 1) / 365.0

    # 1. ATM IV
    atm_c = calls[(calls["strike"] >= S * 0.96) & (calls["strike"] <= S * 1.04)]["iv"]
    atm_p = puts[(puts["strike"] >= S * 0.96) & (puts["strike"] <= S * 1.04)]["iv"]
    atm_all = pd.concat([atm_c, atm_p]).dropna()
    atm_iv = float(atm_all.median()) if not atm_all.empty else max(hv30, 0.25)
    atm_iv = float(np.clip(atm_iv, 0.08, 2.20))

    # 2. All-chain OI & Volume totals + ITM/OTM breakdown (Futu style)
    c_oi_tot = float(calls["openInterest"].sum())
    c_oi_itm = float(calls[calls["strike"] < S]["openInterest"].sum())
    c_oi_otm = max(0.0, c_oi_tot - c_oi_itm)

    p_oi_tot = float(puts["openInterest"].sum())
    p_oi_itm = float(puts[puts["strike"] > S]["openInterest"].sum())
    p_oi_otm = max(0.0, p_oi_tot - p_oi_itm)

    c_vol_tot = float(calls["volume"].sum())
    c_vol_itm = float(calls[calls["strike"] < S]["volume"].sum())
    c_vol_otm = max(0.0, c_vol_tot - c_vol_itm)

    p_vol_tot = float(puts["volume"].sum())
    p_vol_itm = float(puts[puts["strike"] > S]["volume"].sum())
    p_vol_otm = max(0.0, p_vol_tot - p_vol_itm)

    pc_oi = round(p_oi_tot / c_oi_tot, 2) if c_oi_tot > 0 else 1.0
    pc_vol = round(p_vol_tot / c_vol_tot, 2) if c_vol_tot > 0 else pc_oi
    pc_ratio = pc_oi if (c_oi_tot + p_oi_tot) > 100 else pc_vol

    # 3. Unified strike grid within ±14% of Spot for GEX, Max Pain, OI/Vol charts
    lo_k, hi_k = S * 0.86, S * 1.14
    all_k = sorted(set(calls["strike"].tolist() + puts["strike"].tolist()))
    near_k = [k for k in all_k if lo_k <= k <= hi_k]
    if len(near_k) > 27:
        # Downsample evenly around spot while preserving top OI strikes
        idxs = np.linspace(0, len(near_k) - 1, 27).round().astype(int)
        near_k = sorted(set(near_k[i] for i in idxs))
    if len(near_k) < 7:
        near_k = all_k[:25]

    c_map = calls.set_index("strike").to_dict("index")
    p_map = puts.set_index("strike").to_dict("index")

    # 4. Gamma Exposure (GEX) per strike ($ per 1% spot move = Gamma * OI * 100 * S^2 * 0.01)
    gex_rows = []
    oi_rows = []
    call_wall_k, call_wall_val = round(S * 1.05, 1), -1.0
    put_wall_k, put_wall_val = round(S * 0.95, 1), -1.0

    for k in near_k:
        cr = c_map.get(k)
        pr = p_map.get(k)
        c_oi = float(cr["openInterest"]) if cr else 0.0
        p_oi = float(pr["openInterest"]) if pr else 0.0
        c_vol = float(cr["volume"]) if cr else 0.0
        p_vol = float(pr["volume"]) if pr else 0.0
        c_gam = float(cr["gamma"]) if cr else 0.0
        p_gam = float(pr["gamma"]) if pr else 0.0

        c_gex = c_gam * c_oi * 100.0 * (S * S) * 0.01
        p_gex = -p_gam * p_oi * 100.0 * (S * S) * 0.01

        if k >= S * 0.99 and c_gex > call_wall_val and c_oi > 0:
            call_wall_val = c_gex
            call_wall_k = float(k)
        if k <= S * 1.01 and abs(p_gex) > put_wall_val and p_oi > 0:
            put_wall_val = abs(p_gex)
            put_wall_k = float(k)

        gex_rows.append({"k": float(k), "call_gex": round(c_gex, 0), "put_gex": round(p_gex, 0)})
        oi_rows.append({
            "k": float(k),
            "call_oi": int(c_oi),
            "put_oi": int(p_oi),
            "call_vol": int(c_vol),
            "put_vol": int(p_vol),
        })

    # Compute true dealer Net GEX Profile across spot shifts to locate Zero-Gamma Flip!
    # For each hypothetical spot price S_test in near_k, recalculate total Call_GEX + Put_GEX
    zero_gamma = float(S)
    cum_profile = []
    prev_net = None
    prev_k = None
    found_flip = False

    # Use active OI subset for fast exact GEX curve
    c_active = calls[calls["openInterest"] > 0][["strike", "openInterest", "iv"]].to_numpy()
    p_active = puts[puts["openInterest"] > 0][["strike", "openInterest", "iv"]].to_numpy()

    for row in gex_rows:
        st = row["k"]
        net = 0.0
        for sk, soi, siv in c_active:
            _, g = bs_greeks(st, float(sk), T, RISK_FREE_RATE, float(siv), "call")
            net += g * float(soi) * 100.0 * (st * st) * 0.01
        for sk, soi, siv in p_active:
            _, g = bs_greeks(st, float(sk), T, RISK_FREE_RATE, float(siv), "put")
            net -= g * float(soi) * 100.0 * (st * st) * 0.01
        row["cum_gex"] = round(net, 0)
        if prev_net is not None and not found_flip:
            if (prev_net <= 0 and net >= 0) or (prev_net >= 0 and net <= 0):
                frac = abs(prev_net) / (abs(prev_net) + abs(net) + 1e-9)
                zero_gamma = round(prev_k + frac * (st - prev_k), 2)
                found_flip = True
        prev_net = net
        prev_k = st

    # Current net GEX sign at actual Spot S
    spot_net_gex = 0.0
    for sk, soi, siv in c_active:
        _, g = bs_greeks(S, float(sk), T, RISK_FREE_RATE, float(siv), "call")
        spot_net_gex += g * float(soi) * 100.0 * (S * S) * 0.01
    for sk, soi, siv in p_active:
        _, g = bs_greeks(S, float(sk), T, RISK_FREE_RATE, float(siv), "put")
        spot_net_gex -= g * float(soi) * 100.0 * (S * S) * 0.01

    if not found_flip:
        # If entire window is one sign, place zero_gamma just beyond boundary or at wall midpoint
        zero_gamma = round(S * (0.96 if spot_net_gex >= 0 else 1.04), 2)

    # 5. Max Pain across near_k (exact option-holder expiration payout in $)
    mp_rows = []
    min_payout = float("inf")
    max_pain_k = round(S, 1)
    c_strikes = calls["strike"].to_numpy()
    c_ois = calls["openInterest"].to_numpy()
    p_strikes = puts["strike"].to_numpy()
    p_ois = puts["openInterest"].to_numpy()

    for k_test in near_k:
        c_pay = float(np.sum(np.maximum(0.0, k_test - c_strikes) * c_ois * 100.0))
        p_pay = float(np.sum(np.maximum(0.0, p_strikes - k_test) * p_ois * 100.0))
        tot = c_pay + p_pay
        if tot < min_payout:
            min_payout = tot
            max_pain_k = float(k_test)
        mp_rows.append({"k": float(k_test), "call_pay": round(c_pay, 0), "put_pay": round(p_pay, 0)})

    # 6. Volatility Smile (OTM Puts below Spot, OTM Calls above Spot)
    smile_pts = []
    for k in near_k:
        if k < S and k in p_map:
            iv_v = float(p_map[k]["iv"]) * 100.0
            smile_pts.append({"k": float(k), "iv": round(iv_v, 2)})
        elif k >= S and k in c_map:
            iv_v = float(c_map[k]["iv"]) * 100.0
            smile_pts.append({"k": float(k), "iv": round(iv_v, 2)})

    # 7. IV Rank (honest: uses accumulated iv_history.json if >= 15 days, else null)
    iv_rank = None
    iv_hist_days = len(iv_hist_records)
    if iv_hist_days >= 15:
        vals = [r["iv"] for r in iv_hist_records]
        lo_iv, hi_iv = min(vals), max(vals)
        if hi_iv > lo_iv + 0.5:
            iv_rank = int(round(100.0 * (atm_iv * 100.0 - lo_iv) / (hi_iv - lo_iv)))
            iv_rank = max(0, min(100, iv_rank))

    # 8. ±1σ Probability Cone milestones
    cone_days = sorted(set([7, 14, dte, 45, 60]))
    prob_cone = []
    for cd in cone_days:
        if cd <= 0 or cd > 75:
            continue
        mv = S * atm_iv * math.sqrt(cd / 365.0)
        prob_cone.append({
            "dte": int(cd),
            "upper": round(S + mv, 2),
            "lower": round(max(0.01, S - mv), 2),
        })

    one_sigma = S * atm_iv * math.sqrt(T)
    return {
        "iv_pct": round(atm_iv * 100.0, 2),
        "hv_pct": round(hv30 * 100.0, 2),
        "iv_hv_ratio": round(atm_iv / max(hv30, 0.05), 2),
        "iv_rank": iv_rank,
        "iv_hist_days": iv_hist_days,
        "pc_ratio": pc_ratio,
        "pc_oi": pc_oi,
        "pc_vol": pc_vol,
        "zero_gamma": zero_gamma,
        "spot_net_gex": round(spot_net_gex, 0),
        "gex_positive": bool(spot_net_gex >= 0),
        "put_wall": put_wall_k,
        "call_wall": call_wall_k,
        "max_pain": max_pain_k,
        "exp_low": round(max(0.01, S - one_sigma), 2),
        "exp_high": round(S + one_sigma, 2),
        "gex_profile": gex_rows,
        "max_pain_profile": mp_rows,
        "oi_profile": oi_rows,
        "oi_summary": {
            "call_total": int(c_oi_tot), "call_itm": int(c_oi_itm), "call_otm": int(c_oi_otm),
            "put_total": int(p_oi_tot), "put_itm": int(p_oi_itm), "put_otm": int(p_oi_otm),
        },
        "vol_summary": {
            "call_total": int(c_vol_tot), "call_itm": int(c_vol_itm), "call_otm": int(c_vol_otm),
            "put_total": int(p_vol_tot), "put_itm": int(p_vol_itm), "put_otm": int(p_vol_otm),
        },
        "hv_series": hv_series,
        "iv_series": iv_hist_records[-45:],
        "smile": smile_pts,
        "term_structure": term_structure,
        "prob_cone": prob_cone,
    }


# =============================================================================
# 3b. GEX LEVELS PUBLISHING (analytics-only, for every queued ticker)
# =============================================================================
def build_level_record(
    sym: str,
    name_en: str,
    name_zh: str,
    is_etf: bool,
    spot: float,
    expiry: Optional[str],
    dte: int,
    ana: Dict[str, Any],
) -> Dict[str, Any]:
    """Analytics-only dealer-level record for one queued ticker.

    Published to data/gex_levels.json for EVERY ticker whose chain was
    analysed, including tickers where no strategy could be formed — the
    GEX tab previously went blank for those names even though the levels
    (call wall / put wall / zero-gamma flip / net GEX / max pain) had
    already been computed and were thrown away.
    """
    return {
        "ticker": sym,
        "name_en": name_en,
        "name_zh": name_zh,
        "is_etf": bool(is_etf),
        "spot": round(float(spot), 2),
        "expiry": expiry,
        "dte": int(dte),
        "call_wall": ana.get("call_wall"),
        "put_wall": ana.get("put_wall"),
        "zero_gamma": ana.get("zero_gamma"),
        "net_gex": ana.get("spot_net_gex"),
        "gex_positive": ana.get("gex_positive"),
        "max_pain": ana.get("max_pain"),
        "iv_pct": ana.get("iv_pct"),
        "pc_ratio": ana.get("pc_ratio"),
        "gex_profile": ana.get("gex_profile") or [],
    }


def write_gex_levels(
    sink: Dict[str, Dict[str, Any]],
    now_hkt: str,
    session_date_ny: str,
    path: Path = GEX_LEVELS_PATH,
) -> bool:
    """Write data/gex_levels.json from the collected sink.

    Fail-safe: an empty sink (no live chains fetched this run) preserves
    the previous file untouched and returns False.
    """
    if not sink:
        return False
    payload = {
        "updated_at_hkt": now_hkt,
        "session_date_ny": session_date_ny,
        "count": len(sink),
        "levels": [sink[k] for k in sorted(sink)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


# =============================================================================
# 4. 8-STRATEGY 100% DEFINED-RISK LEG BUILDER
# =============================================================================
def pick_by_delta(df: pd.DataFrame, target_delta: float, min_k: Optional[float] = None, max_k: Optional[float] = None) -> Optional[pd.Series]:
    sub = df.copy()
    if min_k is not None:
        sub = sub[sub["strike"] >= min_k]
    if max_k is not None:
        sub = sub[sub["strike"] <= max_k]
    if sub.empty:
        return None
    # Prefer liquid contracts (non-zero OI or volume)
    liq = sub[(sub["openInterest"] >= 10) | (sub["volume"] >= 5)]
    if not liq.empty:
        sub = liq
    idx = (sub["delta"] - target_delta).abs().idxmin()
    return sub.loc[idx]


def pick_by_strike(df: pd.DataFrame, target_k: float, min_k: Optional[float] = None, max_k: Optional[float] = None) -> Optional[pd.Series]:
    sub = df.copy()
    if min_k is not None:
        sub = sub[sub["strike"] >= min_k]
    if max_k is not None:
        sub = sub[sub["strike"] <= max_k]
    if sub.empty:
        return None
    idx = (sub["strike"] - target_k).abs().idxmin()
    return sub.loc[idx]


def leg_dict(row: pd.Series, side: int, opt_type: str) -> Dict[str, Any]:
    return {
        "side": side,  # +1 BUY, -1 SELL
        "type": opt_type,
        "strike": round(float(row["strike"]), 2),
        "prem": round(float(row["mid"]), 2),
        "bid": round(float(row["bid"]), 2),
        "ask": round(float(row["ask"]), 2),
        "delta": round(float(row["delta"]), 2),
        "iv": round(float(row["iv"]) * 100.0, 1),
        "oi": int(row["openInterest"]),
        "vol": int(row["volume"]),
    }


def build_strategy(
    strat_name: str,
    S: float,
    dte: int,
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    ana: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    T = max(dte, 1) / 365.0
    sigma = ana["iv_pct"] / 100.0
    pw = ana["put_wall"]
    cw = ana["call_wall"]

    legs: List[Dict[str, Any]] = []
    cat = "BULL"
    zh_name = ""
    max_profit: Optional[float] = None  # None = Unlimited
    max_loss = 0.0
    net_cashflow = 0.0  # >0 credit, <0 debit
    breakevens: List[float] = []
    pop = 50
    rr_str = "--"

    if strat_name == "Bull Put Spread":
        cat, zh_name = "BULL", "牛市看跌價差（收租）"
        # Short put near Put Wall (or ~-0.25 delta), long put 3-6% lower
        short_row = pick_by_delta(puts, -0.26, max_k=S * 0.99)
        if short_row is None:
            return None
        # Nudge toward Put Wall if within reasonable delta
        if S * 0.90 <= pw <= S * 0.985:
            pw_row = pick_by_strike(puts, pw)
            if pw_row is not None and -0.36 <= float(pw_row["delta"]) <= -0.14:
                short_row = pw_row
        sk = float(short_row["strike"])
        wing_target = sk * 0.955
        long_row = pick_by_strike(puts, wing_target, max_k=sk - 0.5)
        if long_row is None:
            return None
        lk = float(long_row["strike"])
        width = sk - lk
        credit = float(short_row["mid"]) - float(long_row["mid"])
        if width <= 0.5 or credit <= 0.08 or credit < width * 0.12 or credit >= width * 0.85:
            return None
        legs = [leg_dict(short_row, -1, "put"), leg_dict(long_row, 1, "put")]
        net_cashflow = credit
        max_profit = credit
        max_loss = width - credit
        be = sk - credit
        breakevens = [round(be, 2)]
        pop = int(round(prob_above(S, be, T, sigma) * 100))
        rr_str = f"{(max_profit / max_loss):.2f}R (收租)"

    elif strat_name == "Bull Call Spread":
        cat, zh_name = "BULL", "牛市看漲價差"
        long_row = pick_by_delta(calls, 0.55)
        if long_row is None:
            return None
        lk = float(long_row["strike"])
        short_target = cw if (cw > lk * 1.03 and cw <= S * 1.18) else S * 1.08
        short_row = pick_by_strike(calls, short_target, min_k=lk + 0.5)
        if short_row is None:
            short_row = pick_by_delta(calls, 0.25, min_k=lk + 0.5)
        if short_row is None:
            return None
        sk = float(short_row["strike"])
        width = sk - lk
        debit = float(long_row["mid"]) - float(short_row["mid"])
        if width <= 0.5 or debit <= 0.10 or debit >= width * 0.78:
            return None
        legs = [leg_dict(long_row, 1, "call"), leg_dict(short_row, -1, "call")]
        net_cashflow = -debit
        max_loss = debit
        max_profit = width - debit
        be = lk + debit
        breakevens = [round(be, 2)]
        pop = int(round(prob_above(S, be, T, sigma) * 100))
        rr_str = f"{(max_profit / max_loss):.2f}R"

    elif strat_name == "Long Call":
        cat, zh_name = "BULL", "買入看漲期權"
        long_row = pick_by_delta(calls, 0.52)
        if long_row is None:
            return None
        debit = float(long_row["mid"])
        if debit <= 0.10:
            return None
        legs = [leg_dict(long_row, 1, "call")]
        net_cashflow = -debit
        max_loss = debit
        max_profit = None  # Unlimited
        be = float(long_row["strike"]) + debit
        breakevens = [round(be, 2)]
        pop = int(round(prob_above(S, be, T, sigma) * 100))
        rr_str = "上行無限 ∞"

    elif strat_name == "Bear Put Spread":
        cat, zh_name = "BEAR", "熊市看跌價差"
        long_row = pick_by_delta(puts, -0.52)
        if long_row is None:
            return None
        lk = float(long_row["strike"])
        short_target = pw if (pw < lk * 0.97 and pw >= S * 0.84) else S * 0.92
        short_row = pick_by_strike(puts, short_target, max_k=lk - 0.5)
        if short_row is None:
            short_row = pick_by_delta(puts, -0.25, max_k=lk - 0.5)
        if short_row is None:
            return None
        sk = float(short_row["strike"])
        width = lk - sk
        debit = float(long_row["mid"]) - float(short_row["mid"])
        if width <= 0.5 or debit <= 0.10 or debit >= width * 0.78:
            return None
        legs = [leg_dict(long_row, 1, "put"), leg_dict(short_row, -1, "put")]
        net_cashflow = -debit
        max_loss = debit
        max_profit = width - debit
        be = lk - debit
        breakevens = [round(be, 2)]
        pop = int(round((1.0 - prob_above(S, be, T, sigma)) * 100))
        rr_str = f"{(max_profit / max_loss):.2f}R"

    elif strat_name == "Bear Call Spread":
        cat, zh_name = "BEAR", "熊市看漲價差（壓頂收租）"
        short_row = pick_by_delta(calls, 0.26, min_k=S * 1.01)
        if short_row is None:
            return None
        if S * 1.015 <= cw <= S * 1.11:
            cw_row = pick_by_strike(calls, cw)
            if cw_row is not None and 0.14 <= float(cw_row["delta"]) <= 0.36:
                short_row = cw_row
        sk = float(short_row["strike"])
        long_row = pick_by_strike(calls, sk * 1.045, min_k=sk + 0.5)
        if long_row is None:
            return None
        lk = float(long_row["strike"])
        width = lk - sk
        credit = float(short_row["mid"]) - float(long_row["mid"])
        if width <= 0.5 or credit <= 0.08 or credit < width * 0.12 or credit >= width * 0.85:
            return None
        legs = [leg_dict(short_row, -1, "call"), leg_dict(long_row, 1, "call")]
        net_cashflow = credit
        max_profit = credit
        max_loss = width - credit
        be = sk + credit
        breakevens = [round(be, 2)]
        pop = int(round((1.0 - prob_above(S, be, T, sigma)) * 100))
        rr_str = f"{(max_profit / max_loss):.2f}R (收租)"

    elif strat_name == "Long Put":
        cat, zh_name = "BEAR", "買入看跌期權"
        long_row = pick_by_delta(puts, -0.50)
        if long_row is None:
            return None
        debit = float(long_row["mid"])
        if debit <= 0.10:
            return None
        legs = [leg_dict(long_row, 1, "put")]
        net_cashflow = -debit
        max_loss = debit
        max_profit = max(0.0, float(long_row["strike"]) - debit)
        be = float(long_row["strike"]) - debit
        breakevens = [round(be, 2)]
        pop = int(round((1.0 - prob_above(S, be, T, sigma)) * 100))
        rr_str = "高槓桿空頭"

    elif strat_name == "Iron Condor":
        cat, zh_name = "NEUTRAL", "鐵鷹價差（雙向收租）"
        sp = pick_by_delta(puts, -0.20, max_k=S * 0.985)
        sc = pick_by_delta(calls, 0.20, min_k=S * 1.015)
        if sp is None or sc is None:
            return None
        sp_k, sc_k = float(sp["strike"]), float(sc["strike"])
        wing = max(2.0, round(S * 0.025, 0))
        lp = pick_by_strike(puts, sp_k - wing, max_k=sp_k - 0.5)
        lc = pick_by_strike(calls, sc_k + wing, min_k=sc_k + 0.5)
        if lp is None or lc is None:
            return None
        lp_k, lc_k = float(lp["strike"]), float(lc["strike"])
        w_put = sp_k - lp_k
        w_call = lc_k - sc_k
        max_w = max(w_put, w_call)
        credit = (float(sp["mid"]) - float(lp["mid"])) + (float(sc["mid"]) - float(lc["mid"]))
        if max_w <= 0.5 or credit <= 0.15 or credit < max_w * 0.15 or credit >= max_w * 0.85:
            return None
        legs = [
            leg_dict(lp, 1, "put"),
            leg_dict(sp, -1, "put"),
            leg_dict(sc, -1, "call"),
            leg_dict(lc, 1, "call"),
        ]
        net_cashflow = credit
        max_profit = credit
        max_loss = max_w - credit
        be_lo = sp_k - credit
        be_hi = sc_k + credit
        breakevens = [round(be_lo, 2), round(be_hi, 2)]
        p_in = prob_above(S, be_lo, T, sigma) - prob_above(S, be_hi, T, sigma)
        pop = int(round(max(0.05, min(0.95, p_in)) * 100))
        rr_str = f"{(max_profit / max_loss):.2f}R (雙向收租)"

    elif strat_name == "Long Strangle":
        cat, zh_name = "VOL", "買入寬跨式（波動爆發）"
        lc = pick_by_delta(calls, 0.34, min_k=S * 1.005)
        lp = pick_by_delta(puts, -0.34, max_k=S * 0.995)
        if lc is None or lp is None:
            return None
        debit = float(lc["mid"]) + float(lp["mid"])
        if debit <= 0.20:
            return None
        legs = [leg_dict(lc, 1, "call"), leg_dict(lp, 1, "put")]
        net_cashflow = -debit
        max_loss = debit
        max_profit = None  # Unlimited
        be_lo = float(lp["strike"]) - debit
        be_hi = float(lc["strike"]) + debit
        breakevens = [round(be_lo, 2), round(be_hi, 2)]
        p_out = 1.0 - max(0.0, prob_above(S, be_lo, T, sigma) - prob_above(S, be_hi, T, sigma))
        pop = int(round(max(0.10, min(0.85, p_out)) * 100))
        rr_str = "雙向無限 ∞"
    else:
        return None

    return {
        "cat": cat,
        "strategy": strat_name,
        "strategy_zh": zh_name,
        "legs": legs,
        "net_cashflow": round(net_cashflow, 2),
        "is_credit": net_cashflow > 0,
        "max_profit": None if max_profit is None else round(max_profit, 2),
        "max_loss": round(max_loss, 2),
        "breakevens": breakevens,
        "pop": max(5, min(95, pop)),
        "rr": rr_str,
    }


def build_rationale(
    sym: str,
    S: float,
    dte: int,
    strat: Dict[str, Any],
    ana: Dict[str, Any],
    sig_info: Optional[Dict[str, Any]],
    quality_grade: Optional[str],
) -> Tuple[str, str]:
    iv = ana["iv_pct"]
    hv = ana["hv_pct"]
    zg = ana["zero_gamma"]
    pw = ana["put_wall"]
    cw = ana["call_wall"]
    gex_zh = "正 Gamma 穩定區" if ana["gex_positive"] else "負 Gamma 波動放大區"
    gex_en = "Positive-Gamma pinning zone" if ana["gex_positive"] else "Negative-Gamma momentum zone"
    iv_zh = f"IV ({iv:.1f}%) 低於 30D HV ({hv:.1f}%)，期權相對便宜" if iv < hv else f"IV ({iv:.1f}%) 高於 30D HV ({hv:.1f}%)，期權溢價偏貴"
    iv_en = f"IV ({iv:.1f}%) < 30D HV ({hv:.1f}%), making options relatively cheap" if iv < hv else f"IV ({iv:.1f}%) > 30D HV ({hv:.1f}%), offering rich seller premium"
    sig_zh = f"觸發主站「{sig_info['strategy']}」(信心 {sig_info['conviction']})" if sig_info else "結合多因子與期權籌碼掃描"
    sig_en = f"Triggered '{sig_info['strategy']}' (conv {sig_info['conviction']})" if sig_info else "Selected via Factor Lab & options flow"
    q_zh = f"、基本面體質 {quality_grade}" if quality_grade else ""
    q_en = f", Quality {quality_grade}" if quality_grade else ""

    name = strat["strategy"]
    ml_100 = int(round(strat["max_loss"] * 100))
    be_txt = " / ".join(f"${b:.2f}" for b in strat["breakevens"])

    if name == "Bull Put Spread":
        zh = f"{sym} {sig_zh}{q_zh}；現價 ${S:.2f} 處於「{gex_zh}」，且 {iv_zh}。系統在下方「看跌牆 ${pw:g}」附近賣出 Put 並買入下方保護腿鎖死風險（最大虧損 ${ml_100:,}/口），到期守在 {be_txt} 上方即獲利。"
        en = f"{sym}: {sig_en}{q_en}. Spot (${S:.2f}) sits in {gex_en} and {iv_en}. Selling the Put near the ${pw:g} Put Wall with a lower protective wing locks max risk at ${ml_100:,}/ct; profitable above {be_txt}."
    elif name == "Bull Call Spread":
        zh = f"{sym} {sig_zh}{q_zh}；現價 ${S:.2f} 位於「{gex_zh}」，P/C 比 {ana['pc_ratio']}。以 {dte}D 買入平價 Call 並賣出上方「看漲牆 ${cw:g}」降低權利金成本、提升盈虧比至 {strat['rr']}，最大風險鎖死 ${ml_100:,}/口。"
        en = f"{sym}: {sig_en}{q_en}. Spot (${S:.2f}) in {gex_en} with P/C {ana['pc_ratio']}. Buying ATM Call and selling near the ${cw:g} Call Wall slashes cost and boosts R:R to {strat['rr']} (max risk ${ml_100:,}/ct)."
    elif name == "Long Call":
        zh = f"{sym} {sig_zh}{q_zh}；{iv_zh}，適合直接買方進攻。挑選 {dte}D 約 0.52 Delta Call 保留完整上行爆發空間（打和點 {be_txt}），最大虧損嚴格鎖定於權利金 ${ml_100:,}/口。"
        en = f"{sym}: {sig_en}{q_en}. {iv_en}, ideal for clean debit leverage. Selecting a {dte}D ~0.52 Delta Call captures uncapped upside above {be_txt} while capping max loss at ${ml_100:,}/ct."
    elif name == "Bear Put Spread":
        zh = f"{sym} {sig_zh}；現價 ${S:.2f} 位於零 Gamma (${zg:.1f}) 附近的「{gex_zh}」，{iv_zh}。買入平價 Put 並賣出下方「看跌牆 ${pw:g}」對沖時間損耗，最大虧損鎖死 ${ml_100:,}/口，目標鎖定看跌牆。"
        en = f"{sym}: {sig_en}. Spot (${S:.2f}) sits in {gex_en} (0G ${zg:.1f}) and {iv_en}. Buying ATM Put and selling near the ${pw:g} Put Wall trims theta drag with max risk capped at ${ml_100:,}/ct."
    elif name == "Bear Call Spread":
        zh = f"{sym} {sig_zh}；現價受壓於零 Gamma (${zg:.1f}) 且 {iv_zh}，直接追空容易遭 IV 回落侵蝕。改在上方「看漲牆 ${cw:g}」賣出 Call 並買入保護翼；只要到期未突破 {be_txt}，下跌或橫盤均穩收權利金！"
        en = f"{sym}: {sig_en}. Capped below 0G (${zg:.1f}) while {iv_en}. Selling Call spread at the ${cw:g} Call Wall collects rich theta; wins on drops or sideways chop below {be_txt}."
    elif name == "Long Put":
        zh = f"{sym} {sig_zh}；技術面走弱且 {iv_zh}（P/C 比 {ana['pc_ratio']}）。挑選 {dte}D 平價 Long Put（成本 ${ml_100:,}/口），向下直指看跌牆 ${pw:g}，最大風險完全鎖死於權利金。"
        en = f"{sym}: {sig_en}. Weak technical tape with {iv_en} (P/C {ana['pc_ratio']}). A {dte}D ATM Long Put costs ${ml_100:,}/ct with defined risk targeting the ${pw:g} Put Wall."
    elif name == "Iron Condor":
        zh = f"{sym} 現價 ${S:.2f} 處於上下雙牆（看跌牆 ${pw:g} ～ 看漲牆 ${cw:g}）之間，{iv_zh}。建立 {dte}D 鐵鷹價差雙向收租並於兩翼買入保護腿鎖死風險；到期落在 {be_txt} 寬廣區間內即可穩收時間價值（估算勝率 {strat['pop']}%）！"
        en = f"{sym} (${S:.2f}) is bracketed between Put Wall ${pw:g} and Call Wall ${cw:g} with {iv_en}. A {dte}D Iron Condor sells both wings with capped risk, winning anywhere between {be_txt} ({strat['pop']}% est. POP)."
    else:  # Long Strangle
        zh = f"{sym} 處於低波幅壓縮狀態且 {iv_zh}。建立 {dte}D 寬跨式買方組合（買 OTM Call + 買 OTM Put），無論向上或向下大突破（走出 {be_txt} 區間）都能獲取大波動利潤，最大虧損鎖死 ${ml_100:,}/口。"
        en = f"{sym} shows compressed volatility with {iv_en}. A {dte}D Long Strangle buys both OTM wings to capture an explosive move beyond {be_txt} in either direction, risk capped at ${ml_100:,}/ct."

    return zh, en


# =============================================================================
# 5. ANALYZE ONE TICKER END-TO-END
# =============================================================================
def analyze_ticker(
    sym: str,
    name_en: str,
    name_zh: str,
    is_etf: bool,
    sig_info: Optional[Dict[str, Any]],
    factor_info: Optional[Dict[str, Any]],
    us_regime: str,
    iv_hist: Dict[str, List[Dict[str, Any]]],
    forced_strategy: Optional[str] = None,
    levels_sink: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    try:
        tk = yf.Ticker(sym)
        hist = tk.history(period="6mo", interval="1d", auto_adjust=True)
        if hist is None or len(hist) < 35:
            return None
        close = hist["Close"].dropna()
        S = float(close.iloc[-1])
        prev_c = float(close.iloc[-2]) if len(close) >= 2 else S
        chg_pct = ((S - prev_c) / prev_c) * 100.0 if prev_c > 0 else 0.0

        # Realized 30D HV + rolling series (last 45 days)
        log_ret = np.log(close / close.shift(1)).dropna()
        roll_hv = log_ret.rolling(30).std() * math.sqrt(252.0) * 100.0
        hv30_pct = float(roll_hv.dropna().iloc[-1]) if not roll_hv.dropna().empty else 25.0
        hv30 = max(0.08, hv30_pct / 100.0)
        hv_tail = roll_hv.dropna().tail(45)
        hv_series = [{"d": idx.strftime("%m/%d"), "hv": round(float(v), 2)} for idx, v in hv_tail.items()]

        # Technical context for strategy routing
        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else ema20
        bb_std = close.rolling(20).std()
        bb_width = (2.0 * bb_std / close.rolling(20).mean()).dropna()
        bb_pctile = float((bb_width <= bb_width.iloc[-1]).mean() * 100.0) if len(bb_width) >= 20 else 50.0

        expiries = tk.options
        if not expiries:
            return None
        exp_str, dte, all_exps = pick_target_expiry(expiries)
        if not exp_str:
            return None

        chain = tk.option_chain(exp_str)
        T = max(dte, 1) / 365.0
        calls = clean_chain_side(chain.calls, S, T, "call", hv30)
        puts = clean_chain_side(chain.puts, S, T, "put", hv30)
        if len(calls) < 4 or len(puts) < 4:
            return None

        # Quick term structure across up to 4 expiries
        term_structure = []
        picked_for_ts = []
        for target_d in [7, dte, 60, 120]:
            cand = min(all_exps, key=lambda x: abs(x[1] - target_d))
            if cand[0] not in [p[0] for p in picked_for_ts]:
                picked_for_ts.append(cand)
        for ts_exp, ts_dte in picked_for_ts[:4]:
            if ts_exp == exp_str:
                atm_tmp = pd.concat([
                    calls[(calls["strike"] >= S * 0.96) & (calls["strike"] <= S * 1.04)]["iv"],
                    puts[(puts["strike"] >= S * 0.96) & (puts["strike"] <= S * 1.04)]["iv"],
                ]).dropna()
                if not atm_tmp.empty:
                    term_structure.append({"exp": ts_exp, "dte": ts_dte, "iv": round(float(atm_tmp.median()) * 100.0, 2)})
            else:
                try:
                    c2 = tk.option_chain(ts_exp)
                    c2_df = c2.calls
                    atm2 = c2_df[(c2_df["strike"] >= S * 0.97) & (c2_df["strike"] <= S * 1.03)]["impliedVolatility"].dropna()
                    atm2 = atm2[(atm2 >= 0.06) & (atm2 <= 2.5)]
                    if not atm2.empty:
                        term_structure.append({"exp": ts_exp, "dte": ts_dte, "iv": round(float(atm2.median()) * 100.0, 2)})
                except Exception:
                    pass
        term_structure.sort(key=lambda x: x["dte"])

        # Update persistent IV history for this symbol
        today_str = datetime.now(HKT).strftime("%Y-%m-%d")
        atm_now = pd.concat([
            calls[(calls["strike"] >= S * 0.96) & (calls["strike"] <= S * 1.04)]["iv"],
            puts[(puts["strike"] >= S * 0.96) & (puts["strike"] <= S * 1.04)]["iv"],
        ]).dropna()
        atm_iv_pct = round(float(atm_now.median()) * 100.0, 2) if not atm_now.empty else round(hv30_pct, 2)
        recs = iv_hist.get(sym, [])
        if not recs or recs[-1].get("d") != today_str:
            recs.append({"d": today_str, "iv": atm_iv_pct, "hv": round(hv30_pct, 2)})
            recs = recs[-252:]
        else:
            recs[-1]["iv"] = atm_iv_pct
            recs[-1]["hv"] = round(hv30_pct, 2)
        iv_hist[sym] = recs

        ana = compute_analytics(S, dte, calls, puts, hv30, hv_series, term_structure, recs)
        # Publish the dealer levels for every analysed chain, even when no
        # strategy is formed below (or the name is skipped as an anomaly):
        # the levels come from the real chain and stay valid on their own.
        if levels_sink is not None:
            levels_sink[sym] = build_level_record(sym, name_en, name_zh, is_etf, S, exp_str, dte, ana)
        # Skip M&A buyout-pinned anomalies (e.g., IV collapsed < 40% of realized HV)
        if ana["iv_hv_ratio"] < 0.42:
            return None
        er_days, er_en, er_zh, er_safe = get_earnings_days(tk, is_etf)

        # Decide ordered strategy candidates based on real market signals + IV/HV + GEX + BB Squeeze
        iv_ratio = ana["iv_hv_ratio"]
        quality_grade = factor_info.get("quality_grade") if factor_info else None
        direction = None
        if sig_info:
            direction = "BEAR" if sig_info.get("direction") == "SELL" else "BULL"
        elif sym in ("SPY", "IWM") and abs(S - ana["max_pain"]) / S < 0.04 and iv_ratio >= 0.92:
            direction = "NEUTRAL"
        elif bb_pctile <= 22 and iv_ratio < 0.98:
            direction = "VOL"
        elif S > ema20 and S >= sma50:
            direction = "BULL"
        elif S < ema20 and S < sma50:
            direction = "BEAR"
        else:
            direction = "NEUTRAL" if iv_ratio >= 1.0 else ("BEAR" if "BEAR" in us_regime else "BULL")

        if forced_strategy:
            candidates = [forced_strategy]
        elif direction == "BULL":
            if iv_ratio >= 0.98:
                candidates = ["Bull Put Spread", "Bull Call Spread", "Long Call"]
            elif iv_ratio < 0.93 and S < 250 and (sig_info and sig_info.get("conviction", 0) >= 6.8):
                candidates = ["Long Call", "Bull Call Spread", "Bull Put Spread"]
            else:
                candidates = ["Bull Call Spread", "Bull Put Spread", "Long Call"]
        elif direction == "BEAR":
            if iv_ratio >= 0.98:
                candidates = ["Bear Call Spread", "Bear Put Spread", "Long Put"]
            elif iv_ratio < 0.85 and S < 200:
                candidates = ["Long Put", "Bear Put Spread", "Bear Call Spread"]
            else:
                candidates = ["Bear Put Spread", "Bear Call Spread", "Long Put"]
        elif direction == "NEUTRAL":
            candidates = ["Iron Condor", "Bull Put Spread", "Bear Call Spread"]
        else:  # VOL
            candidates = ["Long Strangle", "Bull Call Spread", "Bear Put Spread"]

        strat = None
        for cname in candidates:
            strat = build_strategy(cname, S, dte, calls, puts, ana)
            if strat is not None:
                break
        if strat is None:
            return None

        # Signal badge text
        if sig_info:
            q_part = f" • 體質 {quality_grade}" if quality_grade else ""
            q_part_en = f" • Grade {quality_grade}" if quality_grade else ""
            badge_zh = f"{sig_info['strategy']} • ML {sig_info.get('conviction', 0):.1f}{q_part}"
            badge_en = f"{sig_info['strategy']} • ML {sig_info.get('conviction', 0):.1f}{q_part_en}"
        elif is_etf:
            gex_lbl = "正 Gamma 黏著" if ana["gex_positive"] else "負 Gamma 放大"
            badge_zh = f"US: {us_regime} • {gex_lbl}"
            badge_en = f"US: {us_regime} • {'Pos GEX' if ana['gex_positive'] else 'Neg GEX'}"
        else:
            f_score = factor_info.get("autopilot_score", 0) if factor_info else 0
            badge_zh = f"多因子 {f_score:.0f}分 • 體質 {quality_grade or 'N/A'}" + (" • BB壓縮" if bb_pctile <= 25 else "")
            badge_en = f"Factor {f_score:.0f} • Grade {quality_grade or 'N/A'}" + (" • BB Squeeze" if bb_pctile <= 25 else "")

        reason_zh, reason_en = build_rationale(sym, S, dte, strat, ana, sig_info, quality_grade)
        if not er_safe:
            reason_zh = f"⚠ 注意：距財報僅 {er_days} 天，隱含波幅跳動劇烈，請減半倉位或等財報後進場。 " + reason_zh
            reason_en = f"⚠ Caution: Earnings in {er_days}d (high IV crush risk). Size down or wait post-earnings. " + reason_en

        return {
            "id": f"{sym.lower()}-{strat['strategy'].lower().replace(' ', '-')}",
            "ticker": sym,
            "name_en": name_en,
            "name_zh": name_zh,
            "is_etf": is_etf,
            "cat": strat["cat"],
            "strategy": strat["strategy"],
            "strategy_zh": strat["strategy_zh"],
            "signal_badge_zh": badge_zh,
            "signal_badge_en": badge_en,
            "has_live_signal": sig_info is not None,
            "spot": round(S, 2),
            "chg_pct": round(chg_pct, 2),
            "expiry": exp_str,
            "dte": dte,
            "pop": strat["pop"],
            "rr": strat["rr"],
            "net_cashflow": strat["net_cashflow"],
            "is_credit": strat["is_credit"],
            "max_profit": strat["max_profit"],
            "max_loss": strat["max_loss"],
            "breakevens": strat["breakevens"],
            "legs": strat["legs"],
            "earnings_days": er_days,
            "earnings_en": er_en,
            "earnings_zh": er_zh,
            "earnings_safe": er_safe,
            "bb_pctile": round(bb_pctile, 1),
            "reason_zh": reason_zh,
            "reason_en": reason_en,
            "analytics": ana,
        }
    except Exception as e:
        print(f"[warn] {sym} options analysis failed: {e}")
        return None


# =============================================================================
# 6. MAIN ORCHESTRATOR
# =============================================================================
def main() -> None:
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")
    signals_data = load_json_safe(SIGNALS_PATH)
    factors_data = load_json_safe(FACTORS_PATH)
    iv_hist = load_json_safe(IV_HISTORY_PATH)

    market_regime = signals_data.get("market_regime", {})
    us_regime = str(market_regime.get("US", "NEUTRAL"))
    vix_val = market_regime.get("vix")
    leading = signals_data.get("leading_indicators", {})

    # Map factor metadata by US ticker
    factor_map: Dict[str, Dict[str, Any]] = {}
    for st in factors_data.get("stocks", []):
        if st.get("region") == "US":
            factor_map[st["ticker"]] = st

    # Map live US signals by ticker (deduped)
    sig_map: Dict[str, Dict[str, Any]] = {}
    for s in signals_data.get("signals", []):
        if s.get("region") == "US" and s.get("ticker") not in INVERSE_OR_SKIP:
            tk = s["ticker"]
            # Prefer higher conviction if duplicate
            if tk not in sig_map or s.get("conviction", 0) > sig_map[tk].get("conviction", 0):
                sig_map[tk] = s

    # Build ordered scan list (benchmarks + live US signals + top Factor Lab / liquid names, max 13 symbols)
    queue: List[Tuple[str, str, str, bool]] = []
    seen = set()

    for sym, n_en, n_zh, is_etf in CORE_BENCHMARKS:
        queue.append((sym, n_en, n_zh, is_etf))
        seen.add(sym)

    # Add ALL live US signals sorted by conviction (queue widened so every
    # live US signal gets a GEX levels record, not just the top 6)
    live_us_sorted = sorted(sig_map.values(), key=lambda x: x.get("conviction", 0), reverse=True)
    for s in live_us_sorted:
        sym = s["ticker"]
        if sym not in seen:
            queue.append((sym, s.get("name", sym), s.get("name_zh", sym), False))
            seen.add(sym)

    # Top US Factor Lab stocks
    us_factors = [st for st in factors_data.get("stocks", []) if st.get("region") == "US" and st["ticker"] not in INVERSE_OR_SKIP]
    for st in us_factors[:4]:
        sym = st["ticker"]
        if sym not in seen and len(queue) < 12:
            queue.append((sym, st.get("name", sym), st.get("name_zh", sym), False))
            seen.add(sym)

    # Liquid bellwethers to ensure diverse strategy archetypes (Iron Condor / Strangle / Bull / Bear)
    for sym, n_en, n_zh in LIQUID_FALLBACK_STOCKS:
        if sym not in seen and len(queue) < 14:
            queue.append((sym, n_en, n_zh, False))
            seen.add(sym)

    print(f"[options_engine] Scanning {len(queue)} liquid US option chains (Regime={us_regime})...")
    ideas: List[Dict[str, Any]] = []
    levels_sink: Dict[str, Dict[str, Any]] = {}
    for sym, n_en, n_zh, is_etf in queue:
        idea = analyze_ticker(
            sym=sym,
            name_en=n_en,
            name_zh=n_zh,
            is_etf=is_etf,
            sig_info=sig_map.get(sym),
            factor_info=factor_map.get(sym),
            us_regime=us_regime,
            iv_hist=iv_hist,
            levels_sink=levels_sink,
        )
        if idea is not None:
            ideas.append(idea)
            print(f"  [OK] {sym:5s} -> {idea['strategy']:16s} | Exp {idea['expiry']} ({idea['dte']}d) | IV {idea['analytics']['iv_pct']:5.1f}% vs HV {idea['analytics']['hv_pct']:5.1f}% | POP {idea['pop']}%")

    # Ensure Neutral (Iron Condor) and Volatility Breakout (Long Strangle) are represented if market fits
    existing_cats = {x["cat"] for x in ideas}
    if "NEUTRAL" not in existing_cats:
        for sym, n_en, n_zh, is_etf in CORE_BENCHMARKS:
            ic = analyze_ticker(sym, n_en, n_zh, is_etf, None, None, us_regime, iv_hist, forced_strategy="Iron Condor", levels_sink=levels_sink)
            if ic is not None:
                ic["signal_badge_zh"] = f"雙牆區間收租 • 看跌牆 ${ic['analytics']['put_wall']:g} – 看漲牆 ${ic['analytics']['call_wall']:g}"
                ic["signal_badge_en"] = f"Wall-to-Wall Range • ${ic['analytics']['put_wall']:g}–${ic['analytics']['call_wall']:g}"
                ideas.append(ic)
                print(f"  [+IC] {sym:5s} -> Iron Condor | Exp {ic['expiry']} ({ic['dte']}d) | POP {ic['pop']}%")
                break

    if "VOL" not in existing_cats:
        # Pick a liquid non-ETF stock (high OI & low IV/HV or tight BB Squeeze) for Long Strangle breakout
        vol_cands = sorted(
            [x for x in ideas if not x["is_etf"] and x["earnings_safe"] and x["analytics"]["oi_summary"]["call_total"] >= 5000],
            key=lambda x: (x["analytics"]["iv_hv_ratio"], x["bb_pctile"]),
        )
        for vc in vol_cands[:3]:
            sym = vc["ticker"]
            ls = analyze_ticker(
                sym, vc["name_en"], vc["name_zh"], False,
                sig_map.get(sym), factor_map.get(sym), us_regime, iv_hist,
                forced_strategy="Long Strangle", levels_sink=levels_sink,
            )
            if ls is not None:
                ls["signal_badge_zh"] = f"低波壓縮待爆 • IV/HV {ls['analytics']['iv_hv_ratio']}×"
                ls["signal_badge_en"] = f"Vol Squeeze Breakout • IV/HV {ls['analytics']['iv_hv_ratio']}x"
                ideas.append(ls)
                print(f"  [+VOL] {sym:5s} -> Long Strangle | Exp {ls['expiry']} ({ls['dte']}d) | POP {ls['pop']}%")
                break

    # Publish GEX levels for every queued ticker whose chain was analysed,
    # including names with no strategy idea. An empty sink (no live chains
    # fetched at all) preserves the previous levels file.
    session_date_ny = datetime.now(NY).strftime("%Y-%m-%d")
    if write_gex_levels(levels_sink, now_hkt, session_date_ny):
        print(f"[options_engine] Wrote {len(levels_sink)} GEX level records to {GEX_LEVELS_PATH}")
    elif GEX_LEVELS_PATH.exists():
        print("[options_engine] No live chains fetched; preserving previous data/gex_levels.json")

    if not ideas and OUTPUT_PATH.exists():
        print("[warn] No live options chains fetched; preserving previous data/options_ideas.json")
        return

    # Sort: Live signals & benchmarks first, then POP/quality
    ideas.sort(key=lambda x: (0 if x["is_etf"] else (1 if x["has_live_signal"] else 2), -x["pop"], x["ticker"]))

    # Save persistent IV history & output payload
    save_iv_history(iv_hist)

    payload = {
        "updated_at_hkt": now_hkt,
        "count": len(ideas),
        "market_context": {
            "us_regime": us_regime,
            "vix": vix_val,
            "vix_ratio": leading.get("vix_ratio"),
            "leading_level": leading.get("level", "CALM"),
        },
        "strategy_counts": {
            "ALL": len(ideas),
            "BULL": sum(1 for x in ideas if x["cat"] == "BULL"),
            "BEAR": sum(1 for x in ideas if x["cat"] == "BEAR"),
            "NEUTRAL": sum(1 for x in ideas if x["cat"] == "NEUTRAL"),
            "VOL": sum(1 for x in ideas if x["cat"] == "VOL"),
        },
        "ideas": ideas,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[options_engine] Wrote {len(ideas)} live options strategies to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
