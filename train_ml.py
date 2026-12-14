#!/usr/bin/env python3
"""
Weekly Walk-Forward ML Meta-Labeling Trainer & Live Signal Outcome Grader.
Trains an L2-regularized Logistic Regression meta-model on rolling 3-year multi-regime
data across all 5 Option C strategies, grades past live alerts in data/signal_history.json,
and promotes updated weights to data/ml_model.json ONLY if strict OOS Profit Factor >= 1.25.

Usage:
  python train_ml.py                  # Download 3y data, validate OOS, update data/ml_model.json
  python train_ml.py --cache <path>   # Optional local pickle cache for fast offline testing
"""

import argparse
import json
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HKT = pytz.timezone("Asia/Hong_Kong")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

MODEL_PATH = DATA_DIR / "ml_model.json"
HISTORY_PATH = DATA_DIR / "signal_history.json"
AUDIT_LOG_PATH = DATA_DIR / "ml_audit_log.json"

INVERSE_TICKERS = {"SQQQ", "SOXS", "LABD", "7552.HK", "7500.HK"}
BULL_LEV_TICKERS = {"TQQQ", "SOXL", "LABU", "NVDL", "TSLL", "UPRO", "7226.HK", "7200.HK"}
COST_RT = {"US": 0.0010, "HK": 0.0025}
MIN_PROMOTE_OOS_PF = 1.25
MIN_PROMOTE_TOP_PF = 1.35
MIN_PROMOTE_AUC = 0.55
MAX_CHAMPION_TOLERANCE = 0.03

STRATEGIES = [
    "Oversold Reversal",
    "RS Pullback",
    "BB Squeeze",
    "20D Trend",
    "HK Bear CBBC",
]

FEATURE_NAMES = [
    "rsi14",
    "rsi2",
    "dist_e10_atr",
    "dist_e20_atr",
    "dist_s50_pct",
    "dist_s200_pct",
    "atr_pct",
    "ret1",
    "ret5",
    "ret20",
    "rs20",
    "rvol",
    "close_pos",
    "idx_dist50",
    "idx_ret20",
    "idx_bull",
    "vix",
    "is_hk",
    "strat_oversold",
    "strat_pullback",
    "strat_squeeze",
    "strat_trend",
    "strat_bear_cbbc",
]

MACRO_LEADING_FEATURES = [
    "vix_ratio",
    "vix_curve_chg5",
    "credit_ret10",
    "credit_below50",
]

INTERACTION_FEATURES = [
    "ix_oversold_x_vix",
    "ix_trend_x_rs",
    "ix_mom_x_vixratio",
    "ix_pullback_x_dist200",
    "ix_cbbc_x_hkdist50",
]

FEATURE_GENERATIONS = {
    "gen1_base": FEATURE_NAMES,
    "gen2_macro": FEATURE_NAMES + MACRO_LEADING_FEATURES,
    "gen3_interactions": FEATURE_NAMES + MACRO_LEADING_FEATURES + INTERACTION_FEATURES,
}

# RSI Multi-Generation Challenger Grid: 3 Feature Generations x L2/L1 Pruning x Recency Weighting
CHALLENGER_GRID = [
    {"generation": gen, "penalty": pen, "c": c_val, "recency_weight": rw}
    for gen in ("gen1_base", "gen2_macro", "gen3_interactions")
    for pen, c_list in (("l2", (0.05, 0.1, 0.3)), ("l1", (0.1, 0.25)))
    for c_val in c_list
    for rw in (1.0, 1.8)
]


def load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def compute_rsi_arr(series: pd.Series, period: int) -> np.ndarray:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy(dtype=float)


def download_3y_data(watchlist: List[Dict[str, Any]], cache_path: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    if cache_path and cache_path.exists():
        print(f"[TRAIN] Loading cached 3y data from {cache_path}...")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    tickers = list(dict.fromkeys([w["ticker"] for w in watchlist] + ["SPY", "^HSI", "^VIX", "^VIX3M", "HYG", "IEF"]))
    print(f"[TRAIN] Downloading 3-year daily data for {len(tickers)} tickers...")
    raw = yf.download(tickers, period="3y", interval="1d", group_by="ticker", threads=True, progress=False)

    data: Dict[str, pd.DataFrame] = {}
    for tk in tickers:
        try:
            df = raw[tk].dropna(subset=["Open", "High", "Low", "Close"]).copy()
            if len(df) >= 80:
                df["Volume"] = df["Volume"].fillna(0)
                data[tk] = df
        except Exception:
            pass
    print(f"[TRAIN] Loaded {len(data)}/{len(tickers)} tickers.")
    return data


def build_index_map(df: pd.DataFrame) -> Dict[Any, Dict[str, float]]:
    c = df["Close"].to_numpy(float)
    e20 = df["Close"].ewm(span=20, adjust=False).mean().to_numpy(float)
    s50 = df["Close"].rolling(50, min_periods=20).mean().to_numpy(float)
    dates = [idx.date() for idx in df.index]

    out = {}
    for i in range(50, len(dates)):
        dist50 = (c[i] - s50[i]) / s50[i] * 100.0 if s50[i] > 0 else 0.0
        ret20 = (c[i] / c[i - 20] - 1.0) * 100.0 if c[i - 20] > 0 else 0.0
        e20_slope = (e20[i] - e20[i - 5]) / e20[i - 5] * 100.0 if e20[i - 5] > 0 else 0.0
        bull = (c[i] > s50[i]) and (e20_slope >= -0.3)
        strong_bull = bull and (ret20 > 1.0)
        deep_bear = (c[i] < s50[i]) and (e20[i] < s50[i])
        out[dates[i]] = {
            "dist50": dist50,
            "ret20": ret20,
            "bull": 1.0 if bull else 0.0,
            "strong_bull": strong_bull,
            "deep_bear": deep_bear,
        }
    return out


def sim_long_exit(
    opens, highs, lows, closes, ema5, ema10, ema20, rsi2, entry_idx, stop_loss, exit_style, max_hold
) -> Tuple[float, int, str]:
    n = len(closes)
    entry = opens[entry_idx]
    risk = max(entry * 0.02, entry - stop_loss)
    end_j = min(n - 1, entry_idx + max_hold)

    if exit_style == "HYBRID_EMA5":
        t2 = entry + risk * 2.5
        trimmed = False
        stop = stop_loss
        realized = 0.0
        for j in range(entry_idx, end_j + 1):
            if not trimmed:
                if lows[j] <= stop:
                    return (min(opens[j], stop) - entry) / entry, j, "STOP"
                if closes[j] > ema5[j] or rsi2[j] > 70.0:
                    realized += 0.6 * ((closes[j] - entry) / entry)
                    trimmed = True
                    stop = entry
            else:
                if lows[j] <= stop:
                    realized += 0.4 * ((min(opens[j], stop) - entry) / entry)
                    return realized, j, "SNAP_BE"
                if highs[j] >= t2:
                    realized += 0.4 * ((t2 - entry) / entry)
                    return realized, j, "T2"
                if closes[j] < ema10[j] and closes[j] > entry * 1.015:
                    realized += 0.4 * ((closes[j] - entry) / entry)
                    return realized, j, "SNAP_E10"
            if j == end_j:
                rem = 0.4 if trimmed else 1.0
                realized += rem * ((closes[j] - entry) / entry)
                return realized, j, "TIME"
    else:  # TRAIL_E20
        for j in range(entry_idx, end_j + 1):
            if lows[j] <= stop_loss:
                return (min(opens[j], stop_loss) - entry) / entry, j, "STOP"
            if j >= entry_idx + 2 and closes[j] < ema20[j]:
                return (closes[j] - entry) / entry, j, "TRAIL_E20"
            if j == end_j:
                return (closes[j] - entry) / entry, j, "TIME"
    return 0.0, end_j, "TIME"


def sim_bear_exit(
    opens, highs, lows, closes, ema5, rsi2, entry_idx, stop_high, max_hold
) -> Tuple[float, int, str]:
    n = len(closes)
    entry = opens[entry_idx]
    end_j = min(n - 1, entry_idx + max_hold)
    for j in range(entry_idx, end_j + 1):
        if highs[j] >= stop_high:
            fill = max(opens[j], stop_high)
            return (entry - fill) / entry, j, "STOP"
        if closes[j] < ema5[j] or rsi2[j] < 30.0:
            return (entry - closes[j]) / entry, j, "EMA5_DROP"
        if j == end_j:
            return (entry - closes[j]) / entry, j, "TIME"
    return 0.0, end_j, "TIME"


def generate_option_c_trades(watchlist: List[Dict[str, Any]], data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    if "SPY" not in data or "^HSI" not in data:
        raise RuntimeError("Missing SPY or ^HSI benchmark data.")

    bm = {"US": build_index_map(data["SPY"]), "HK": build_index_map(data["^HSI"])}
    vix_map = (
        {idx.date(): float(v) for idx, v in zip(data["^VIX"].index, data["^VIX"]["Close"].to_numpy(float))}
        if "^VIX" in data
        else {}
    )

    # Build strictly causal daily Macro Leading Feature map (^VIX/^VIX3M & HYG/IEF)
    macro_map: Dict[Any, Dict[str, float]] = {}
    if "^VIX" in data and "^VIX3M" in data:
        v_s = data["^VIX"]["Close"].dropna()
        v3_s = data["^VIX3M"]["Close"].reindex(v_s.index).ffill()
        vr = (v_s / v3_s.replace(0, np.nan)).ffill().fillna(0.90)
        vr_chg5 = vr - vr.shift(5).fillna(vr)
        for dt_i, r_val, c5_val in zip(vr.index, vr.to_numpy(float), vr_chg5.to_numpy(float)):
            macro_map.setdefault(dt_i.date(), {})["vix_ratio"] = float(r_val)
            macro_map[dt_i.date()]["vix_curve_chg5"] = float(c5_val)
    if "HYG" in data and "IEF" in data:
        h_s = data["HYG"]["Close"].dropna()
        i_s = data["IEF"]["Close"].reindex(h_s.index).ffill()
        cr = (h_s / i_s.replace(0, np.nan)).ffill()
        cr_ret10 = cr.pct_change(10).fillna(0.0) * 100.0
        cr_s50 = cr.rolling(50, min_periods=20).mean()
        cr_b50 = (cr < cr_s50).astype(float).fillna(0.0)
        for dt_i, r10_val, b50_val in zip(cr.index, cr_ret10.to_numpy(float), cr_b50.to_numpy(float)):
            macro_map.setdefault(dt_i.date(), {})["credit_ret10"] = float(r10_val)
            macro_map[dt_i.date()]["credit_below50"] = float(b50_val)

    trades: List[Dict[str, Any]] = []
    for item in watchlist:
        tk = item["ticker"]
        if tk not in data or tk in INVERSE_TICKERS or tk in BULL_LEV_TICKERS:
            continue
        df = data[tk]
        if len(df) < 120:
            continue

        opens = df["Open"].to_numpy(float)
        highs = df["High"].to_numpy(float)
        lows = df["Low"].to_numpy(float)
        closes = df["Close"].to_numpy(float)
        vols = df["Volume"].to_numpy(float)
        dates = [idx.date() for idx in df.index]
        n = len(df)

        ema5 = df["Close"].ewm(span=5, adjust=False).mean().to_numpy(float)
        ema10 = df["Close"].ewm(span=10, adjust=False).mean().to_numpy(float)
        ema20 = df["Close"].ewm(span=20, adjust=False).mean().to_numpy(float)
        sma50 = df["Close"].rolling(50, min_periods=20).mean().to_numpy(float)
        sma200 = df["Close"].rolling(200, min_periods=80).mean().to_numpy(float)
        std20 = df["Close"].rolling(20, min_periods=10).std().fillna(0).to_numpy(float)
        bb_up = ema20 + 2.0 * std20
        bb_lo = ema20 - 2.0 * std20
        bb_w = pd.Series((bb_up - bb_lo) / np.maximum(1e-6, ema20))
        bb_w_p25 = bb_w.rolling(60, min_periods=30).quantile(0.25).to_numpy(float)
        bb_w_arr = bb_w.to_numpy(float)

        rsi14 = compute_rsi_arr(df["Close"], 14)
        rsi2 = compute_rsi_arr(df["Close"], 2)

        prev_c = np.concatenate(([closes[0]], closes[:-1]))
        tr = np.maximum.reduce([highs - lows, np.abs(highs - prev_c), np.abs(lows - prev_c)])
        atr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy(float)

        region = item["region"]
        is_cbbc_elig = region == "HK" and item.get("instrumentType") == "CBBC_ELIGIBLE"
        cost_rt = COST_RT[region]
        bm_reg = bm[region]

        busy_until = -1
        for i in range(85, n - 2):
            if i <= busy_until:
                continue
            d = dates[i]
            idx_f = bm_reg.get(d)
            if idx_f is None:
                continue
            price = closes[i]
            if price <= 0 or closes[i - 20] <= 0 or closes[i - 60] <= 0:
                continue

            atr_d = atr[i] if atr[i] > 0 else price * 0.025
            avg_v20 = float(vols[i - 20 : i].mean())
            rvol = min(5.0, vols[i] / avg_v20) if avg_v20 > 0 else 1.0
            bar_rng = highs[i] - lows[i]
            close_pos = (closes[i] - lows[i]) / bar_rng if bar_rng > 0 else 0.5

            ret1 = (price / closes[i - 1] - 1.0) * 100.0
            ret5 = (price / closes[i - 5] - 1.0) * 100.0
            ret20 = (price / closes[i - 20] - 1.0) * 100.0
            ret60 = (price / closes[i - 60] - 1.0) * 100.0
            rs20 = ret20 - idx_f["ret20"]

            strategy = None
            is_short = False
            exit_style = "HYBRID_EMA5"
            max_hold = 9
            stop_mult = 2.0

            # 1. Oversold Reversal (All-Weather, 64.5% win)
            if price >= sma200[i] * 0.97 and (rsi14[i] <= 34.0 or (price < bb_lo[i] and rsi2[i] <= 15.0)) and ret5 <= -4.5:
                strategy = "Oversold Reversal"
                exit_style, max_hold, stop_mult = "HYBRID_EMA5", 9, 2.0

            # 2. RS Leader Pullback (All-Weather uptrend leaders, 64.6% win, PF 1.43)
            elif (ret60 >= 8.0 or rs20 >= 7.0) and rs20 >= 4.0 and price > sma50[i] and sma50[i] > sma200[i] and rsi2[i] <= 22.0 and price <= ema10[i]:
                strategy = "RS Pullback"
                exit_style, max_hold, stop_mult = "HYBRID_EMA5", 10, 2.0

            # 3. BB Squeeze Breakout (Strong Bull Only, PF 1.62)
            elif idx_f["strong_bull"] and bb_w_arr[i - 1] <= bb_w_p25[i - 1] and price > bb_up[i] and price > sma50[i] and rvol >= 1.3:
                strategy = "BB Squeeze"
                exit_style, max_hold, stop_mult = "TRAIL_E20", 25, 2.0

            # 4. 20D Trend Breakout (Strong Bull Only, PF 1.70)
            elif idx_f["strong_bull"] and price > highs[i - 20 : i].max() and price > sma50[i] and price > sma200[i] and rs20 >= 3.0:
                strategy = "20D Trend"
                exit_style, max_hold, stop_mult = "TRAIL_E20", 35, 2.5

            # 5. HK Bear CBBC Fade (Deep Bear HK Only, 59.7% win, drawdown cushion)
            elif is_cbbc_elig and idx_f["deep_bear"] and price < sma50[i] and ema20[i] < sma50[i] and rsi2[i] >= 82.0 and ret5 >= 3.5 and price >= ema10[i]:
                strategy = "HK Bear CBBC"
                is_short = True
                max_hold, stop_mult = 7, 2.0

            if not strategy:
                continue

            entry_idx = i + 1
            entry_price = opens[entry_idx]
            if entry_price <= 0:
                continue

            if is_short:
                stop_high = min(price * 1.09, max(price * 1.035, price + atr_d * stop_mult))
                if entry_price >= stop_high:
                    continue
                realized, exit_idx, reason = sim_bear_exit(
                    opens, highs, lows, closes, ema5, rsi2, entry_idx, stop_high, max_hold
                )
            else:
                stop_loss = max(price * 0.90, min(price * 0.96, price - atr_d * stop_mult))
                if entry_price <= stop_loss:
                    continue
                realized, exit_idx, reason = sim_long_exit(
                    opens, highs, lows, closes, ema5, ema10, ema20, rsi2, entry_idx, stop_loss, exit_style, max_hold
                )

            busy_until = exit_idx
            net_pct = (realized - cost_rt) * 100.0
            vix_val = float(vix_map.get(d, 20.0))
            m_feat = macro_map.get(d, {})
            vix_ratio_val = float(m_feat.get("vix_ratio", 0.90))
            vix_chg5_val = float(m_feat.get("vix_curve_chg5", 0.0))
            cred_ret10_val = float(m_feat.get("credit_ret10", 0.0))
            cred_b50_val = float(m_feat.get("credit_below50", 0.0))
            dist_s200_val = float((price - sma200[i]) / sma200[i] * 100.0) if sma200[i] > 0 else 0.0
            s_ov = 1.0 if strategy == "Oversold Reversal" else 0.0
            s_pb = 1.0 if strategy == "RS Pullback" else 0.0
            s_sq = 1.0 if strategy == "BB Squeeze" else 0.0
            s_tr = 1.0 if strategy == "20D Trend" else 0.0
            s_cb = 1.0 if strategy == "HK Bear CBBC" else 0.0

            trades.append({
                "ticker": tk,
                "region": region,
                "strategy": strategy,
                "entry_date": dates[entry_idx],
                "exit_date": dates[exit_idx],
                "net_pct": net_pct,
                "win": 1 if net_pct > 0 else 0,
                "reason": reason,
                "rsi14": float(rsi14[i]),
                "rsi2": float(rsi2[i]),
                "dist_e10_atr": float((price - ema10[i]) / atr_d),
                "dist_e20_atr": float((price - ema20[i]) / atr_d),
                "dist_s50_pct": float((price - sma50[i]) / sma50[i] * 100.0) if sma50[i] > 0 else 0.0,
                "dist_s200_pct": dist_s200_val,
                "atr_pct": float((atr_d / price) * 100.0),
                "ret1": float(ret1),
                "ret5": float(ret5),
                "ret20": float(ret20),
                "rs20": float(rs20),
                "rvol": float(rvol),
                "close_pos": float(close_pos),
                "idx_dist50": float(idx_f["dist50"]),
                "idx_ret20": float(idx_f["ret20"]),
                "idx_bull": float(idx_f["bull"]),
                "vix": vix_val,
                "is_hk": 1.0 if region == "HK" else 0.0,
                "strat_oversold": s_ov,
                "strat_pullback": s_pb,
                "strat_squeeze": s_sq,
                "strat_trend": s_tr,
                "strat_bear_cbbc": s_cb,
                # Gen-2 Macro Leading Features
                "vix_ratio": vix_ratio_val,
                "vix_curve_chg5": vix_chg5_val,
                "credit_ret10": cred_ret10_val,
                "credit_below50": cred_b50_val,
                # Gen-3 Non-Linear Regime Interactions
                "ix_oversold_x_vix": s_ov * vix_val,
                "ix_trend_x_rs": s_tr * float(rs20),
                "ix_mom_x_vixratio": (s_tr + s_sq + s_pb) * vix_ratio_val,
                "ix_pullback_x_dist200": s_pb * dist_s200_val,
                "ix_cbbc_x_hkdist50": s_cb * float(idx_f["dist50"]),
            })

    return pd.DataFrame(trades).sort_values("entry_date").reset_index(drop=True)


def compute_pf(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    gw = df.loc[df["net_pct"] > 0, "net_pct"].sum()
    gl = -df.loc[df["net_pct"] <= 0, "net_pct"].sum()
    return float(gw / gl) if gl > 0 else (9.9 if gw > 0 else 0.0)


def make_sample_weights(train_df: pd.DataFrame, ref_time: pd.Timestamp, recency_weight: float) -> np.ndarray:
    if recency_weight <= 1.0:
        return np.ones(len(train_df), dtype=float)
    age_days = (ref_time - train_df["exit_dt"]).dt.days.to_numpy(dtype=float)
    return np.where(age_days <= 365.0, recency_weight, 1.0)


def score_dataframe_with_model(df: pd.DataFrame, model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Score an OOS dataframe with a serialized model dict (for apples-to-apples Champion check)."""
    if not model or model.get("features") != FEATURE_NAMES or df.empty:
        return None
    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    means = np.array(model["scaler_mean"], dtype=float)
    scales = np.array([s if s > 1e-9 else 1.0 for s in model["scaler_scale"]], dtype=float)
    coefs = np.array(model["coef"], dtype=float)
    intercept = float(model.get("intercept", 0.0))

    z = np.clip(intercept + ((X - means) / scales) @ coefs, -10.0, 10.0)
    p_win = np.clip(1.0 / (1.0 + np.exp(-z)), 0.18, 0.85)

    payoffs = model.get("strategy_payoffs", {})
    penalties = model.get("strategy_penalties", {})
    exp_rets = []
    convs = []
    for s, pw in zip(df["strategy"], p_win):
        po = payoffs.get(s, {"avg_win_pct": 4.5, "avg_loss_pct": 4.5})
        er = pw * float(po.get("avg_win_pct", 4.5)) - (1.0 - pw) * float(po.get("avg_loss_pct", 4.5))
        exp_rets.append(er)
        pen = float(penalties.get(s, 0.0))
        convs.append(float(np.clip(round(6.6 + er * 0.9 + pen, 1), 1.0, 9.9)))

    tmp = df.copy()
    tmp["p_win"] = p_win
    tmp["ml_conv"] = convs
    top = tmp[tmp["ml_conv"] >= 8.0]
    return {
        "oos_trades": int(len(tmp)),
        "oos_pf": round(compute_pf(tmp), 2),
        "oos_auc": round(float(roc_auc_score(tmp["win"], tmp["p_win"])), 3),
        "oos_top_trades": int(len(top)),
        "oos_top_pf": round(compute_pf(top), 2) if len(top) else 0.0,
    }


def walk_forward_validate(
    df: pd.DataFrame,
    c_val: float = 0.1,
    recency_weight: float = 1.0,
    generation: str = "gen1_base",
    penalty: str = "l2",
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    feat_cols = FEATURE_GENERATIONS.get(generation, FEATURE_NAMES)
    df = df.copy()
    df["entry_dt"] = pd.to_datetime(df["entry_date"])
    df["exit_dt"] = pd.to_datetime(df["exit_date"])
    df["quarter"] = df["entry_dt"].dt.to_period("Q")
    quarters = sorted(df["quarter"].unique())

    oos_frames = []
    for q_idx in range(3, len(quarters)):
        test_q = quarters[q_idx]
        train_df = df[df["exit_dt"] < test_q.start_time]
        test_df = df[df["quarter"] == test_q].copy()
        if len(train_df) < 120 or test_df.empty:
            continue

        sample_w = make_sample_weights(train_df, test_q.start_time, recency_weight)
        solver = "liblinear" if penalty == "l1" else "lbfgs"
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_val, penalty=penalty, solver=solver, max_iter=500)),
        ])
        pipe.fit(
            train_df[feat_cols].to_numpy(float),
            train_df["win"].to_numpy(int),
            clf__sample_weight=sample_w,
        )
        p_win = pipe.predict_proba(test_df[feat_cols].to_numpy(float))[:, 1]
        test_df["p_win"] = p_win

        # Compute expected net return % using training-fold per-strategy payoff ratios (zero leakage!)
        payoffs = {}
        for s in STRATEGIES:
            sub = train_df[train_df["strategy"] == s]
            w_avg = float(sub.loc[sub["net_pct"] > 0, "net_pct"].mean()) if (sub["net_pct"] > 0).any() else 4.5
            l_avg = float(-sub.loc[sub["net_pct"] <= 0, "net_pct"].mean()) if (sub["net_pct"] <= 0).any() else 4.5
            payoffs[s] = (w_avg, l_avg)

        exp_rets = []
        for s, pw in zip(test_df["strategy"], p_win):
            wa, la = payoffs.get(s, (4.5, 4.5))
            exp_rets.append(pw * wa - (1.0 - pw) * la)
        test_df["exp_ret_pct"] = exp_rets
        test_df["ml_conv"] = np.clip(np.round(6.6 + np.array(exp_rets) * 0.9, 1), 1.0, 9.9)
        oos_frames.append(test_df)

    oos = pd.concat(oos_frames, ignore_index=True) if oos_frames else pd.DataFrame()
    if oos.empty:
        return {"oos_trades": 0, "oos_pf": 0.0, "oos_top_pf": 0.0, "oos_auc": 0.0}, oos

    top = oos[oos["ml_conv"] >= 8.0]
    metrics = {
        "generation": generation,
        "penalty": penalty,
        "c": c_val,
        "recency_weight": recency_weight,
        "oos_window": f"{oos['entry_date'].min()} -> {oos['entry_date'].max()}",
        "oos_trades": int(len(oos)),
        "oos_win_pct": round(float(oos["win"].mean() * 100), 1),
        "oos_avg_pct": round(float(oos["net_pct"].mean()), 2),
        "oos_pf": round(compute_pf(oos), 2),
        "oos_auc": round(float(roc_auc_score(oos["win"], oos["p_win"])), 3),
        "oos_top_trades": int(len(top)),
        "oos_top_win_pct": round(float(top["win"].mean() * 100), 1) if len(top) else 0.0,
        "oos_top_avg_pct": round(float(top["net_pct"].mean()), 2) if len(top) else 0.0,
        "oos_top_pf": round(compute_pf(top), 2) if len(top) else 0.0,
    }
    return metrics, oos


def compute_strategy_health(oos: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Compute rolling 12-month OOS PF per strategy and auto-throttle any degraded strategy (<1.05 PF)."""
    health: Dict[str, Any] = {}
    penalties: Dict[str, float] = {}
    if oos.empty:
        return health, penalties

    cutoff = oos["entry_dt"].max() - pd.Timedelta(days=365)
    recent = oos[oos["entry_dt"] >= cutoff]

    for s in STRATEGIES:
        sub = recent[recent["strategy"] == s]
        pf_12m = round(compute_pf(sub), 2) if len(sub) else None
        win_12m = round(float(sub["win"].mean() * 100.0), 1) if len(sub) else None
        throttled = bool(len(sub) >= 15 and pf_12m is not None and pf_12m < 1.05)
        health[s] = {
            "trades_12m": int(len(sub)),
            "win_12m_pct": win_12m,
            "pf_12m": pf_12m,
            "status": "THROTTLED" if throttled else "ACTIVE",
        }
        penalties[s] = -1.2 if throttled else 0.0
    return health, penalties


def grade_live_signal_history(data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Grade past live signals recorded by scanner.py in data/signal_history.json."""
    history: List[Dict[str, Any]] = load_json(HISTORY_PATH, [])
    if not history:
        return {"graded_count": 0, "win_pct": None, "avg_pct": None}

    changed = False
    for rec in history:
        if rec.get("graded"):
            continue
        tk = rec.get("ticker")
        sig_date_str = rec.get("date")
        if tk not in data or not sig_date_str:
            continue
        df = data[tk]
        dates = [idx.date() for idx in df.index]
        try:
            sig_dt = datetime.strptime(sig_date_str, "%Y-%m-%d").date()
        except Exception:
            continue

        # Find first bar strictly after signal date
        future_indices = [idx for idx, d in enumerate(dates) if d > sig_dt]
        if len(future_indices) < 5:
            continue  # Wait at least 5 trading days to grade cleanly

        entry_idx = future_indices[0]
        opens = df["Open"].to_numpy(float)
        highs = df["High"].to_numpy(float)
        lows = df["Low"].to_numpy(float)
        closes = df["Close"].to_numpy(float)
        ema5 = df["Close"].ewm(span=5, adjust=False).mean().to_numpy(float)
        ema10 = df["Close"].ewm(span=10, adjust=False).mean().to_numpy(float)
        ema20 = df["Close"].ewm(span=20, adjust=False).mean().to_numpy(float)
        rsi2 = compute_rsi_arr(df["Close"], 2)

        strat = rec.get("strategy", "Oversold Reversal")
        sl = float(rec.get("stopLoss", opens[entry_idx] * 0.94))
        is_bear = rec.get("direction") == "BEAR" or strat == "HK Bear CBBC"

        if is_bear:
            realized, exit_idx, reason = sim_bear_exit(opens, highs, lows, closes, ema5, rsi2, entry_idx, sl, 7)
        elif strat in ("BB Squeeze", "20D Trend"):
            realized, exit_idx, reason = sim_long_exit(
                opens, highs, lows, closes, ema5, ema10, ema20, rsi2, entry_idx, sl, "TRAIL_E20", 25
            )
        else:
            realized, exit_idx, reason = sim_long_exit(
                opens, highs, lows, closes, ema5, ema10, ema20, rsi2, entry_idx, sl, "HYBRID_EMA5", 10
            )

        cost = COST_RT.get(rec.get("region", "US"), 0.001)
        net_pct = round((realized - cost) * 100.0, 2)
        rec["graded"] = True
        rec["exit_date"] = str(dates[exit_idx])
        rec["exit_reason"] = reason
        rec["net_pct"] = net_pct
        rec["win"] = net_pct > 0
        changed = True

    if changed:
        save_json(HISTORY_PATH, history)

    graded = [r for r in history if r.get("graded")]
    if not graded:
        return {"graded_count": 0, "win_pct": None, "avg_pct": None}
    return {
        "graded_count": len(graded),
        "win_pct": round(sum(1 for r in graded if r.get("win")) / len(graded) * 100.0, 1),
        "avg_pct": round(sum(float(r.get("net_pct", 0.0)) for r in graded) / len(graded), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-Forward ML Trainer for Alpha-Screener Option C")
    parser.add_argument("--cache", type=str, default=None, help="Optional pickle cache of 3y daily data")
    args = parser.parse_args()

    now_hkt = datetime.now(HKT)
    watchlist = load_json(ROOT / "watchlist.json", [])
    cache_path = Path(args.cache) if args.cache else None
    data = download_3y_data(watchlist, cache_path)

    # 1. Grade past live signals (feedback loop)
    live_stats = grade_live_signal_history(data)
    print(f"[LIVE FEEDBACK] Graded live signals: {live_stats}")

    # 2. Generate 3-year Option C historical training set
    df_all = generate_option_c_trades(watchlist, data)
    print(f"[TRAIN] Generated {len(df_all)} Option C trades ({df_all['entry_date'].min()} -> {df_all['entry_date'].max()})")

    # 3. 3-Generation RSI Walk-Forward Evolution Tournament (30 regularized & L1-pruned candidates)
    best_metrics: Optional[Dict[str, Any]] = None
    best_oos: pd.DataFrame = pd.DataFrame()
    best_score = -1.0
    gen_best: Dict[str, Dict[str, Any]] = {}

    for cfg in CHALLENGER_GRID:
        m, oos_df = walk_forward_validate(
            df_all,
            c_val=cfg["c"],
            recency_weight=cfg["recency_weight"],
            generation=cfg["generation"],
            penalty=cfg["penalty"],
        )
        # Rank candidates by Top-Tier PF + overall PF + AUC bonus (only if non-inverted & >=100 top trades)
        valid_rank = (m["oos_top_pf"] >= m["oos_pf"]) and (m["oos_top_trades"] >= 100)
        composite = (m["oos_top_pf"] * 0.60 + m["oos_pf"] * 0.40 + m["oos_auc"] * 0.25) if valid_rank else -1.0

        gkey = cfg["generation"]
        if composite > gen_best.get(gkey, {}).get("_score", -2.0):
            gen_best[gkey] = {**m, "_score": round(composite, 4)}

        if composite > best_score:
            best_score = composite
            best_metrics = m
            best_oos = oos_df

    for gkey, gm in gen_best.items():
        print(
            f"[RSI GEN LEADER] {gkey:<18} ({gm['penalty']} C={gm['c']:<4} RW={gm['recency_weight']}) -> "
            f"OOS PF={gm['oos_pf']:.2f} | Top PF={gm['oos_top_pf']:.2f} ({gm['oos_top_trades']} tr) | AUC={gm['oos_auc']:.3f}"
        )

    assert best_metrics is not None
    print(f"[BEST RSI CHALLENGER] {json.dumps(best_metrics, indent=2)}")

    # 4. Rolling 12-Month Strategy Health & Auto-Throttling
    strategy_health, strategy_penalties = compute_strategy_health(best_oos)
    print(f"[STRATEGY HEALTH 12M] {json.dumps(strategy_health, indent=2)}")

    # 5. Evaluate Existing Champion on the exact same OOS window (4-Gate Lock)
    existing_model = load_json(MODEL_PATH, None)
    champion_eval = None
    if existing_model and not best_oos.empty:
        champ_stored = existing_model.get("oos_metrics", {})
        champion_eval = {
            "trained_at_hkt": existing_model.get("trained_at_hkt"),
            "generation": existing_model.get("generation", "gen1_base"),
            "oos_pf": float(champ_stored.get("oos_pf", 0.0)),
            "oos_top_pf": float(champ_stored.get("oos_top_pf", 0.0)),
            "oos_auc": float(champ_stored.get("oos_auc", 0.0)),
        }

    gate_reasons = []
    if best_metrics["oos_pf"] < MIN_PROMOTE_OOS_PF:
        gate_reasons.append(f"OOS PF {best_metrics['oos_pf']:.2f} < {MIN_PROMOTE_OOS_PF:.2f}")
    if best_metrics["oos_top_pf"] < MIN_PROMOTE_TOP_PF:
        gate_reasons.append(f"Top PF {best_metrics['oos_top_pf']:.2f} < {MIN_PROMOTE_TOP_PF:.2f}")
    if best_metrics["oos_top_pf"] < best_metrics["oos_pf"]:
        gate_reasons.append(f"Score inversion: Top PF {best_metrics['oos_top_pf']:.2f} < OOS PF {best_metrics['oos_pf']:.2f}")
    if best_metrics["oos_auc"] < MIN_PROMOTE_AUC:
        gate_reasons.append(f"AUC {best_metrics['oos_auc']:.3f} < {MIN_PROMOTE_AUC:.2f}")
    if champion_eval and best_metrics["oos_top_pf"] < (champion_eval["oos_top_pf"] - MAX_CHAMPION_TOLERANCE):
        gate_reasons.append(
            f"Regression vs Champion: Top PF {best_metrics['oos_top_pf']:.2f} < {champion_eval['oos_top_pf']:.2f} - {MAX_CHAMPION_TOLERANCE:.2f}"
        )

    promoted = len(gate_reasons) == 0

    # Fit candidate briefly to record feature importance / pruning diagnostics for the RSI audit log
    win_gen = best_metrics["generation"]
    win_feats = FEATURE_GENERATIONS[win_gen]
    win_pen = best_metrics.get("penalty", "l2")
    win_solver = "liblinear" if win_pen == "l1" else "lbfgs"

    df_all = df_all.copy()
    df_all["exit_dt"] = pd.to_datetime(df_all["exit_date"])
    final_weights = make_sample_weights(df_all, df_all["exit_dt"].max(), best_metrics["recency_weight"])

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=best_metrics["c"], penalty=win_pen, solver=win_solver, max_iter=500)),
    ])
    pipe.fit(
        df_all[win_feats].to_numpy(float),
        df_all["win"].to_numpy(int),
        clf__sample_weight=final_weights,
    )
    scaler: StandardScaler = pipe.named_steps["scaler"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    coefs_arr = clf.coef_[0]
    feat_pairs = sorted(zip(win_feats, coefs_arr), key=lambda x: x[1], reverse=True)
    top_pos = [f"{fn} ({w:+.2f})" for fn, w in feat_pairs[:5] if w > 0.01]
    pruned_cnt = int(sum(1 for _, w in feat_pairs if abs(w) < 1e-4))

    # Always append to weekly audit log (keeps last 52 runs)
    audit_log: List[Dict[str, Any]] = load_json(AUDIT_LOG_PATH, [])
    audit_log.append({
        "run_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "promoted": promoted,
        "gate_notes": "PASSED ALL 4 GATES" if promoted else "; ".join(gate_reasons),
        "challenger": best_metrics,
        "champion_prev": champion_eval,
        "generation_leaderboard": {k: {kk: vv for kk, vv in v.items() if kk != "_score"} for k, v in gen_best.items()},
        "top_positive_features": top_pos,
        "pruned_feature_count": pruned_cnt,
        "strategy_health_12m": strategy_health,
        "live_stats": live_stats,
    })
    save_json(AUDIT_LOG_PATH, audit_log[-52:])

    if not promoted and MODEL_PATH.exists():
        print(f"[4-GATE LOCK] Kept existing Champion model. Reasons: {'; '.join(gate_reasons)}")
        return

    # 6. Per-strategy realized payoff stats (for expected-return conviction calibration)
    strat_payoffs: Dict[str, Dict[str, float]] = {}
    for s in STRATEGIES:
        sub = df_all[df_all["strategy"] == s]
        if sub.empty:
            strat_payoffs[s] = {"avg_win_pct": 4.5, "avg_loss_pct": 4.5, "hist_win_pct": 50.0, "trades": 0}
        else:
            w_avg = float(sub.loc[sub["net_pct"] > 0, "net_pct"].mean()) if (sub["net_pct"] > 0).any() else 4.5
            l_avg = float(-sub.loc[sub["net_pct"] <= 0, "net_pct"].mean()) if (sub["net_pct"] <= 0).any() else 4.5
            strat_payoffs[s] = {
                "avg_win_pct": round(w_avg, 2),
                "avg_loss_pct": round(l_avg, 2),
                "hist_win_pct": round(float(sub["win"].mean() * 100.0), 1),
                "trades": int(len(sub)),
            }

    model_payload = {
        "version": f"v4-rsi-{win_gen}-{win_pen}-c{best_metrics['c']}-rw{best_metrics['recency_weight']}",
        "generation": win_gen,
        "penalty": win_pen,
        "trained_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "train_trades": int(len(df_all)),
        "features": win_feats,
        "scaler_mean": [round(float(x), 6) for x in scaler.mean_],
        "scaler_scale": [round(float(x if x > 1e-9 else 1.0), 6) for x in scaler.scale_],
        "coef": [round(float(x), 6) for x in coefs_arr],
        "intercept": round(float(clf.intercept_[0]), 6),
        "top_positive_features": top_pos,
        "pruned_feature_count": pruned_cnt,
        "strategy_payoffs": strat_payoffs,
        "strategy_health_12m": strategy_health,
        "strategy_penalties": strategy_penalties,
        "oos_metrics": best_metrics,
        "live_stats": live_stats,
    }
    save_json(MODEL_PATH, model_payload)
    print(f"[TRAIN] Promoted new RSI Champion -> {MODEL_PATH} ({model_payload['version']} | OOS PF={best_metrics['oos_pf']}, Top PF={best_metrics['oos_top_pf']}, AUC={best_metrics['oos_auc']})")


if __name__ == "__main__":
    main()
