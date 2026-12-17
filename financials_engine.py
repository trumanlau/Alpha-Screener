#!/usr/bin/env python3
"""
Deep Financials Data Engine (0 AI Tokens, 100% Free yfinance, 7-Day Smart Cache).

Produces `data/financials_deep.json` strictly conforming to the Canonical JSON Data Contract
for Alpha Quant OS v2 (Sniper Terminal Tabs 2-5 & Valuation/Treemap enrichment).

Usage:
    python financials_engine.py
    python financials_engine.py --force
    python financials_engine.py --limit 10 --workers 6
    python financials_engine.py --tickers AAPL,0700.HK --dry-run
"""

import argparse
import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

warnings.filterwarnings("ignore")

HKT = pytz.timezone("Asia/Hong_Kong")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

WATCHLIST_PATH = ROOT / "watchlist.json"
FACTORS_PATH = DATA_DIR / "factors.json"
SIGNALS_PATH = DATA_DIR / "signals.json"
OUT_PATH = DATA_DIR / "financials_deep.json"

CACHE_DAYS = 7
DEFAULT_WORKERS = 6

INVERSE_TICKERS = {"SQQQ", "SOXS", "LABD", "7552.HK", "7500.HK"}
BULL_LEV_TICKERS = {"TQQQ", "SOXL", "LABU", "NVDL", "TSLL", "UPRO", "7226.HK", "7200.HK"}
EXCLUDED_TICKERS = INVERSE_TICKERS | BULL_LEV_TICKERS

REQUIRED_RECORD_KEYS = (
    "currency",
    "dna",
    "ratios",
    "analyst",
    "surprises",
    "income",
    "balance",
    "cashflow",
    "insight_zh",
    "insight_en",
)


# ---------------------------------------------------------------------------
# Safe Numeric & JSON Helpers
# ---------------------------------------------------------------------------

def load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def _safe_float(
    val: Any,
    ndigits: Optional[int] = None,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if lo is not None and f < lo:
        return None
    if hi is not None and f > hi:
        return None
    if ndigits is not None:
        f = round(f, ndigits)
        if f == -0.0:
            f = 0.0
    return f


def _safe_int(
    val: Any,
    default: Optional[int] = None,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> Optional[int]:
    f = _safe_float(val, ndigits=None, lo=lo, hi=hi)
    if f is None:
        return default
    return int(round(f))


def _safe_amount(val: Any) -> Optional[int]:
    """Raw currency amount rounded to 0 decimals as int."""
    return _safe_int(val, default=None)


def _sanitize_json(obj: Any) -> Any:
    """Recursively ensure no NaN, Infinity, -Infinity, or numpy scalars exist."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return 0.0 if f == -0.0 else f
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def save_json_strict(path: Path, obj: Any) -> None:
    clean = _sanitize_json(obj)
    text = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


# ---------------------------------------------------------------------------
# Universe Loader (watchlist.json + factors.json + signals.json fallback)
# ---------------------------------------------------------------------------

def _infer_region(ticker: str, explicit: Optional[str] = None) -> str:
    if explicit in ("US", "HK"):
        return explicit
    return "HK" if str(ticker).upper().endswith(".HK") else "US"


def _infer_currency(ticker: str, region: str, explicit: Optional[str] = None) -> str:
    if explicit and isinstance(explicit, str) and explicit.strip():
        return explicit.strip().upper()
    return "HKD" if region == "HK" or str(ticker).upper().endswith(".HK") else "USD"


def load_target_universe() -> List[Dict[str, Any]]:
    """
    Build the canonical non-ETF, non-leveraged/inverse stock universe (~149 stocks).
    Matches factor_engine.py exactly while supporting data/factors.json & data/signals.json fallback.
    """
    meta_by_ticker: Dict[str, Dict[str, Any]] = {}
    ordered_tickers: List[str] = []
    etf_tickers: set = set()

    # 1. Watchlist metadata (defines instrumentType & canonical ordering)
    watchlist = load_json(WATCHLIST_PATH, [])
    if isinstance(watchlist, list):
        for w in watchlist:
            tk = str(w.get("ticker", "")).strip()
            if not tk:
                continue
            if w.get("instrumentType") == "ETF":
                etf_tickers.add(tk)
                continue
            if tk in EXCLUDED_TICKERS:
                continue
            reg = _infer_region(tk, w.get("region"))
            cur = _infer_currency(tk, reg, w.get("currency"))
            if tk not in meta_by_ticker:
                ordered_tickers.append(tk)
            meta_by_ticker[tk] = {
                "ticker": tk,
                "region": reg,
                "currency": cur,
                "sector": str(w.get("sector", "") or ""),
                "name_en": str(w.get("name_en", tk) or tk),
                "name_zh": str(w.get("name_zh", tk) or tk),
                "ref_price": None,
            }

    # 2. Enrich / fallback from data/factors.json
    factors_payload = load_json(FACTORS_PATH, {})
    factor_stocks = factors_payload.get("stocks", []) if isinstance(factors_payload, dict) else []
    for s in factor_stocks:
        tk = str(s.get("ticker", "")).strip()
        if not tk or tk in EXCLUDED_TICKERS or tk in etf_tickers:
            continue
        reg = _infer_region(tk, s.get("region"))
        cur = _infer_currency(tk, reg, s.get("currency"))
        ref_price = _safe_float(s.get("price"), lo=1e-6)
        if tk not in meta_by_ticker:
            ordered_tickers.append(tk)
            meta_by_ticker[tk] = {
                "ticker": tk,
                "region": reg,
                "currency": cur,
                "sector": str(s.get("sector", "") or ""),
                "name_en": str(s.get("name", tk) or tk),
                "name_zh": str(s.get("name_zh", tk) or tk),
                "ref_price": ref_price,
            }
        elif ref_price is not None:
            meta_by_ticker[tk]["ref_price"] = ref_price

    # 3. Fallback from data/signals.json if universe is still empty
    if not ordered_tickers:
        sig_payload = load_json(SIGNALS_PATH, {})
        if isinstance(sig_payload, dict):
            candidates: List[Dict[str, Any]] = []
            for key in ("stocks", "all_stocks", "signals"):
                val = sig_payload.get(key)
                if isinstance(val, list):
                    candidates.extend(val)
            for item in candidates:
                if not isinstance(item, dict):
                    continue
                tk = str(item.get("ticker", "")).strip()
                if not tk or tk in EXCLUDED_TICKERS or tk in etf_tickers:
                    continue
                if item.get("instrumentType") == "ETF":
                    continue
                reg = _infer_region(tk, item.get("region"))
                cur = _infer_currency(tk, reg, item.get("currency"))
                if tk not in meta_by_ticker:
                    ordered_tickers.append(tk)
                    meta_by_ticker[tk] = {
                        "ticker": tk,
                        "region": reg,
                        "currency": cur,
                        "sector": str(item.get("sector", "") or ""),
                        "name_en": str(item.get("name", tk) or tk),
                        "name_zh": str(item.get("name_zh", tk) or tk),
                        "ref_price": _safe_float(item.get("price"), lo=1e-6),
                    }

    return [meta_by_ticker[tk] for tk in ordered_tickers]


# ---------------------------------------------------------------------------
# Financial Statement Extraction & Normalization
# ---------------------------------------------------------------------------

def _norm_label(label: Any) -> str:
    return " ".join(str(label).strip().lower().replace("_", " ").split())


def _build_row_index_map(df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {}
    mapping: Dict[str, Any] = {}
    for idx in df.index:
        norm = _norm_label(idx)
        if norm not in mapping:
            mapping[norm] = idx
    return mapping


def _row_val(
    df: Optional[pd.DataFrame],
    col: Any,
    aliases: Sequence[str],
    row_map: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Case-insensitive row lookup across common GAAP/IFRS/bank Yahoo Finance row names."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or col not in df.columns:
        return None
    if row_map is None:
        row_map = _build_row_index_map(df)
    for alias in aliases:
        key = _norm_label(alias)
        orig_idx = row_map.get(key)
        if orig_idx is None:
            continue
        raw_val = df.at[orig_idx, col]
        if isinstance(raw_val, pd.Series):
            raw_val = raw_val.dropna().iloc[0] if not raw_val.dropna().empty else None
        num = _safe_float(raw_val)
        if num is not None:
            return num
    return None


def _parse_period_ts(col: Any) -> Optional[pd.Timestamp]:
    try:
        ts = pd.Timestamp(col)
        if pd.isna(ts):
            return None
        return ts
    except Exception:
        return None


def _format_period(ts: pd.Timestamp, freq: str) -> str:
    if freq == "annual":
        return f"FY{ts.year}"
    quarter = (ts.month - 1) // 3 + 1
    return f"{ts.year}-Q{quarter}"


def _prior_period_label(ts: pd.Timestamp, freq: str) -> str:
    if freq == "annual":
        return f"FY{ts.year - 1}"
    quarter = (ts.month - 1) // 3 + 1
    return f"{ts.year - 1}-Q{quarter}"


def _sorted_period_columns(df: Optional[pd.DataFrame], freq: str) -> List[Tuple[pd.Timestamp, str, Any]]:
    """Return deduplicated (Timestamp, period_label, col_key) sorted oldest -> newest."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    parsed: List[Tuple[pd.Timestamp, str, Any, int]] = []
    for col in df.columns:
        ts = _parse_period_ts(col)
        if ts is None:
            continue
        non_null_cnt = int(df[col].notna().sum())
        if non_null_cnt == 0:
            continue
        label = _format_period(ts, freq)
        parsed.append((ts, label, col, non_null_cnt))

    # Deduplicate by period label, keeping the column with more populated values (tie-break latest date)
    by_label: Dict[str, Tuple[pd.Timestamp, str, Any, int]] = {}
    for item in parsed:
        ts, label, col, cnt = item
        prev = by_label.get(label)
        if prev is None or (cnt, ts) > (prev[3], prev[0]):
            by_label[label] = item

    ordered = sorted(by_label.values(), key=lambda x: x[0])
    return [(ts, label, col) for ts, label, col, _ in ordered]


def _extract_income_series(df: Optional[pd.DataFrame], freq: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Extract up to 5 income statement periods (oldest -> newest) plus full period->revenue lookup
    for FCF margin matching.
    """
    cols = _sorted_period_columns(df, freq)
    if not cols or df is None:
        return [], {}
    row_map = _build_row_index_map(df)

    raw_entries: List[Tuple[pd.Timestamp, Dict[str, Any]]] = []
    rev_by_period: Dict[str, int] = {}
    ni_by_period: Dict[str, int] = {}

    for ts, period, col in cols:
        revenue = _safe_amount(_row_val(df, col, ("Total Revenue", "Operating Revenue", "Revenue"), row_map))
        gross_profit = _safe_amount(_row_val(df, col, ("Gross Profit",), row_map))
        if gross_profit is None and revenue is not None:
            cost_rev = _safe_amount(
                _row_val(df, col, ("Cost Of Revenue", "Reconciled Cost Of Revenue"), row_map)
            )
            if cost_rev is not None:
                gross_profit = revenue - cost_rev

        op_income = _safe_amount(
            _row_val(
                df,
                col,
                ("Operating Income", "Total Operating Income As Reported", "EBIT", "Operating Profit"),
                row_map,
            )
        )
        net_income = _safe_amount(
            _row_val(
                df,
                col,
                (
                    "Net Income",
                    "Net Income Common Stockholders",
                    "Net Income Including Noncontrolling Interests",
                    "Net Income Continuous Operations",
                ),
                row_map,
            )
        )
        eps = _safe_float(_row_val(df, col, ("Diluted EPS", "Basic EPS"), row_map), ndigits=2)

        if all(v is None for v in (revenue, gross_profit, op_income, net_income, eps)):
            continue

        if revenue is not None:
            rev_by_period[period] = revenue
        if net_income is not None:
            ni_by_period[period] = net_income

        gm = _safe_float((gross_profit / revenue) * 100.0, ndigits=1) if (gross_profit is not None and revenue and revenue > 0) else None
        om = _safe_float((op_income / revenue) * 100.0, ndigits=1) if (op_income is not None and revenue and revenue > 0) else None
        nm = _safe_float((net_income / revenue) * 100.0, ndigits=1) if (net_income is not None and revenue and revenue > 0) else None

        raw_entries.append((
            ts,
            {
                "period": period,
                "revenue": revenue,
                "gross_profit": gross_profit,
                "op_income": op_income,
                "net_income": net_income,
                "eps": eps,
                "gross_margin_pct": gm,
                "op_margin_pct": om,
                "net_margin_pct": nm,
                "rev_yoy_pct": None,
                "ni_yoy_pct": None,
            },
        ))

    # Compute true YoY changes across all available periods before slicing to last 5
    for ts, rec in raw_entries:
        prior_label = _prior_period_label(ts, freq)
        prior_rev = rev_by_period.get(prior_label)
        if rec["revenue"] is not None and prior_rev is not None and prior_rev > 0:
            rec["rev_yoy_pct"] = _safe_float(((rec["revenue"] / prior_rev) - 1.0) * 100.0, ndigits=1)

        prior_ni = ni_by_period.get(prior_label)
        if rec["net_income"] is not None and prior_ni is not None and prior_ni > 0:
            rec["ni_yoy_pct"] = _safe_float(((rec["net_income"] / prior_ni) - 1.0) * 100.0, ndigits=1)

    rows = [rec for _, rec in raw_entries[-5:]]
    return rows, rev_by_period


def _extract_balance_series(df: Optional[pd.DataFrame], freq: str) -> List[Dict[str, Any]]:
    cols = _sorted_period_columns(df, freq)
    if not cols or df is None:
        return []
    row_map = _build_row_index_map(df)

    rows: List[Dict[str, Any]] = []
    for _, period, col in cols:
        total_assets = _safe_amount(_row_val(df, col, ("Total Assets",), row_map))
        current_assets = _safe_amount(_row_val(df, col, ("Current Assets", "Total Current Assets"), row_map))
        cash = _safe_amount(
            _row_val(
                df,
                col,
                (
                    "Cash Cash Equivalents And Short Term Investments",
                    "Cash And Cash Equivalents",
                    "Cash Financial",
                    "Cash Equivalents",
                ),
                row_map,
            )
        )
        total_liab = _safe_amount(
            _row_val(df, col, ("Total Liabilities Net Minority Interest", "Total Liabilities"), row_map)
        )
        current_liab = _safe_amount(
            _row_val(df, col, ("Current Liabilities", "Total Current Liabilities"), row_map)
        )
        total_debt = _safe_amount(
            _row_val(df, col, ("Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"), row_map)
        )
        if total_debt is None:
            cur_d = _safe_amount(_row_val(df, col, ("Current Debt", "Current Debt And Capital Lease Obligation"), row_map))
            lt_d = _safe_amount(_row_val(df, col, ("Long Term Debt",), row_map))
            if cur_d is not None or lt_d is not None:
                total_debt = (cur_d or 0) + (lt_d or 0)

        equity = _safe_amount(
            _row_val(
                df,
                col,
                (
                    "Stockholders Equity",
                    "Common Stock Equity",
                    "Total Equity Gross Minority Interest",
                    "Total Stockholder Equity",
                ),
                row_map,
            )
        )

        if all(v is None for v in (total_assets, current_assets, cash, total_liab, current_liab, total_debt, equity)):
            continue

        dta = (
            _safe_float((total_liab / total_assets) * 100.0, ndigits=1)
            if (total_liab is not None and total_assets and total_assets > 0)
            else None
        )
        cr = (
            _safe_float(current_assets / current_liab, ndigits=2, lo=0.0, hi=100.0)
            if (current_assets is not None and current_liab and current_liab > 0)
            else None
        )

        rows.append({
            "period": period,
            "total_assets": total_assets,
            "current_assets": current_assets,
            "cash": cash,
            "total_liab": total_liab,
            "current_liab": current_liab,
            "total_debt": total_debt,
            "equity": equity,
            "debt_to_asset_pct": dta,
            "current_ratio": cr,
        })

    return rows[-5:]


def _extract_cashflow_series(
    df: Optional[pd.DataFrame],
    freq: str,
    rev_by_period: Dict[str, int],
) -> List[Dict[str, Any]]:
    cols = _sorted_period_columns(df, freq)
    if not cols or df is None:
        return []
    row_map = _build_row_index_map(df)

    rows: List[Dict[str, Any]] = []
    for _, period, col in cols:
        op_cf = _safe_amount(
            _row_val(
                df,
                col,
                ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"),
                row_map,
            )
        )
        inv_cf = _safe_amount(
            _row_val(
                df,
                col,
                ("Investing Cash Flow", "Cash Flow From Continuing Investing Activities", "Total Cashflows From Investing Activities"),
                row_map,
            )
        )
        fin_cf = _safe_amount(
            _row_val(
                df,
                col,
                ("Financing Cash Flow", "Cash Flow From Continuing Financing Activities", "Total Cash From Financing Activities"),
                row_map,
            )
        )
        raw_capex = _safe_amount(
            _row_val(
                df,
                col,
                ("Capital Expenditure", "Capital Expenditures", "Purchase Of PPE", "Net PPE Purchase And Sale"),
                row_map,
            )
        )
        capex: Optional[int] = None
        if raw_capex is not None:
            capex = -abs(raw_capex) if raw_capex != 0 else 0

        fcf = _safe_amount(_row_val(df, col, ("Free Cash Flow",), row_map))
        if fcf is None and op_cf is not None and capex is not None:
            fcf = op_cf + capex

        if all(v is None for v in (op_cf, inv_cf, fin_cf, capex, fcf)):
            continue

        rev = rev_by_period.get(period)
        fcf_margin = (
            _safe_float((fcf / rev) * 100.0, ndigits=1)
            if (fcf is not None and rev is not None and rev > 0)
            else None
        )

        rows.append({
            "period": period,
            "op_cf": op_cf,
            "inv_cf": inv_cf,
            "fin_cf": fin_cf,
            "capex": capex,
            "fcf": fcf,
            "fcf_margin_pct": fcf_margin,
        })

    return rows[-5:]


def _extract_surprises(
    eh_df: Optional[pd.DataFrame],
    ed_df: Optional[pd.DataFrame],
) -> List[Dict[str, Any]]:
    """
    Extract up to 4 most recent REPORTED quarters (actual not null), sorted oldest -> newest.
    Primary: earnings_history; Fallback: earnings_dates.
    """
    by_period: Dict[str, Tuple[pd.Timestamp, Dict[str, Any]]] = {}

    def _add_row(ts: pd.Timestamp, actual: Optional[float], estimate: Optional[float], diff: Optional[float], surp_pct: Optional[float]) -> None:
        if actual is None:
            return
        period = _format_period(ts, "quarterly")
        if diff is None and estimate is not None:
            diff = _safe_float(actual - estimate, ndigits=2)
        if surp_pct is None and estimate is not None and abs(estimate) > 1e-9:
            surp_pct = _safe_float(((actual - estimate) / abs(estimate)) * 100.0, ndigits=1)
        item = {
            "period": period,
            "actual": _safe_float(actual, ndigits=2),
            "estimate": _safe_float(estimate, ndigits=2),
            "diff": _safe_float(diff, ndigits=2),
            "surprise_pct": _safe_float(surp_pct, ndigits=1),
        }
        prev = by_period.get(period)
        if prev is None or ts >= prev[0]:
            by_period[period] = (ts, item)

    # 1. Primary: earnings_history (index is quarter date; columns: epsActual, epsEstimate, epsDifference, surprisePercent)
    if eh_df is not None and isinstance(eh_df, pd.DataFrame) and not eh_df.empty:
        col_map = {_norm_label(c): c for c in eh_df.columns}
        c_act = col_map.get("epsactual") or col_map.get("reported eps")
        c_est = col_map.get("epsestimate") or col_map.get("eps estimate")
        c_dif = col_map.get("epsdifference")
        c_sur = col_map.get("surprisepercent") or col_map.get("surprise(%)")

        for idx, row in eh_df.iterrows():
            ts = _parse_period_ts(idx)
            if ts is None and "quarter" in col_map:
                ts = _parse_period_ts(row.get(col_map["quarter"]))
            if ts is None:
                continue
            actual = _safe_float(row.get(c_act)) if c_act is not None else None
            if actual is None:
                continue
            estimate = _safe_float(row.get(c_est)) if c_est is not None else None
            diff = _safe_float(row.get(c_dif)) if c_dif is not None else None
            raw_sur = _safe_float(row.get(c_sur)) if c_sur is not None else None
            surp_pct: Optional[float] = None
            if estimate is not None and abs(estimate) > 1e-9:
                surp_pct = _safe_float(((actual - estimate) / abs(estimate)) * 100.0, ndigits=1)
            elif raw_sur is not None:
                # Yahoo quoteSummary earningsHistory returns decimal (e.g. 0.021 -> 2.1%)
                surp_pct = _safe_float(raw_sur * 100.0 if c_sur == col_map.get("surprisepercent") else raw_sur, ndigits=1)
            _add_row(ts, actual, estimate, diff, surp_pct)

    # 2. Fallback: earnings_dates (index is earnings announcement timestamp)
    if not by_period and ed_df is not None and isinstance(ed_df, pd.DataFrame) and not ed_df.empty:
        col_map = {_norm_label(c): c for c in ed_df.columns}
        c_act = col_map.get("reported eps") or col_map.get("epsactual")
        c_est = col_map.get("eps estimate") or col_map.get("epsestimate")
        c_sur = col_map.get("surprise(%)") or col_map.get("surprise (%)") or col_map.get("surprisepercent")

        for idx, row in ed_df.iterrows():
            ts = _parse_period_ts(idx)
            if ts is None:
                continue
            actual = _safe_float(row.get(c_act)) if c_act is not None else None
            if actual is None:
                continue
            estimate = _safe_float(row.get(c_est)) if c_est is not None else None
            raw_sur = _safe_float(row.get(c_sur)) if c_sur is not None else None
            surp_pct: Optional[float] = None
            if estimate is not None and abs(estimate) > 1e-9:
                surp_pct = _safe_float(((actual - estimate) / abs(estimate)) * 100.0, ndigits=1)
            elif raw_sur is not None:
                surp_pct = _safe_float(raw_sur, ndigits=1)
            # Reported earnings date is typically ~1 month after fiscal quarter end; shift back 45 days to tag quarter cleanly
            q_ts = ts - pd.Timedelta(days=45)
            _add_row(q_ts, actual, estimate, None, surp_pct)

    ordered = sorted(by_period.values(), key=lambda x: x[0])
    return [item for _, item in ordered[-4:]]


def _extract_analyst(
    info: Dict[str, Any],
    rec_df: Optional[pd.DataFrame],
    current_price: Optional[float],
) -> Dict[str, Any]:
    target_mean = _safe_float(info.get("targetMeanPrice"), ndigits=2, lo=1e-6)
    target_high = _safe_float(info.get("targetHighPrice"), ndigits=2, lo=1e-6)
    target_low = _safe_float(info.get("targetLowPrice"), ndigits=2, lo=1e-6)

    upside_pct: Optional[float] = None
    if target_mean is not None and current_price is not None and current_price > 0:
        upside_pct = _safe_float(((target_mean / current_price) - 1.0) * 100.0, ndigits=1, lo=-99.0, hi=1000.0)

    strong_buy = 0
    buy = 0
    hold = 0
    sell = 0
    strong_sell = 0

    if rec_df is not None and isinstance(rec_df, pd.DataFrame) and not rec_df.empty:
        row = None
        if "period" in rec_df.columns:
            matched = rec_df[rec_df["period"].astype(str).str.strip().str.lower() == "0m"]
            if not matched.empty:
                row = matched.iloc[0]
        if row is None:
            row = rec_df.iloc[0]
        col_map = {_norm_label(c): c for c in rec_df.columns}

        def _rec_int(*names: str) -> int:
            for nm in names:
                c = col_map.get(_norm_label(nm))
                if c is not None:
                    v = _safe_int(row.get(c), default=None, lo=0)
                    if v is not None:
                        return v
            return 0

        strong_buy = _rec_int("strongBuy", "strong_buy")
        buy = _rec_int("buy")
        hold = _rec_int("hold")
        sell = _rec_int("sell")
        strong_sell = _rec_int("strongSell", "strong_sell")

    rec_sum = strong_buy + buy + hold + sell + strong_sell
    opinions = _safe_int(info.get("numberOfAnalystOpinions"), default=0, lo=0) or 0
    if opinions == 0 and rec_sum > 0:
        opinions = rec_sum

    raw_key = info.get("recommendationKey")
    key: Optional[str] = None
    if isinstance(raw_key, str):
        cleaned = raw_key.strip().lower()
        if cleaned and cleaned != "none":
            key = cleaned

    return {
        "target_mean": target_mean,
        "target_high": target_high,
        "target_low": target_low,
        "upside_pct": upside_pct,
        "opinions": int(opinions),
        "key": key,
        "strong_buy": int(strong_buy),
        "buy": int(buy),
        "hold": int(hold),
        "sell": int(sell),
        "strong_sell": int(strong_sell),
    }


def _compute_div_yield_pct(info: Dict[str, Any], current_price: Optional[float]) -> Optional[float]:
    """
    Unambiguous dividend yield in percentage points (e.g. 0.44 = 0.44%, valid [0.0, 30.0]).
    Avoids yfinance 1.x decimal-vs-percent ambiguity on info['dividendYield'].
    """
    # 1. Preferred: dividendRate / current_price * 100
    div_rate = _safe_float(info.get("dividendRate"), lo=0.0)
    if div_rate is not None and current_price is not None and current_price > 0:
        if div_rate == 0.0:
            return 0.0
        pct = _safe_float((div_rate / current_price) * 100.0, ndigits=2, lo=0.0, hi=30.0)
        if pct is not None:
            return pct

    # 2. Secondary: trailingAnnualDividendRate / current_price * 100
    t_rate = _safe_float(info.get("trailingAnnualDividendRate"), lo=0.0)
    if t_rate is not None and t_rate > 0 and current_price is not None and current_price > 0:
        pct = _safe_float((t_rate / current_price) * 100.0, ndigits=2, lo=0.0, hi=30.0)
        if pct is not None:
            return pct

    # 3. Tertiary: trailingAnnualDividendYield (always decimal in Yahoo quoteSummary)
    t_yld = _safe_float(info.get("trailingAnnualDividendYield"), lo=0.0, hi=0.30)
    if t_yld is not None:
        return _safe_float(t_yld * 100.0, ndigits=2, lo=0.0, hi=30.0)

    # 4. Fallback: dividendYield (normalize decimal vs percentage points carefully)
    dy = _safe_float(info.get("dividendYield"), lo=0.0)
    if dy is not None:
        five_yr = _safe_float(info.get("fiveYearAvgDividendYield"), lo=0.0, hi=30.0)
        if dy == 0.0:
            return 0.0
        if five_yr is not None and five_yr > 0.2 and dy <= 0.30:
            # Disambiguate using 5-year average (always in percentage points)
            if abs(dy * 100.0 - five_yr) < abs(dy - five_yr):
                dy = dy * 100.0
        return _safe_float(dy, ndigits=2, lo=0.0, hi=30.0)

    return None


def _extract_ratios(
    info: Dict[str, Any],
    current_price: Optional[float],
    income_annual: List[Dict[str, Any]],
    income_quarterly: List[Dict[str, Any]],
    balance_annual: List[Dict[str, Any]],
    balance_quarterly: List[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    latest_inc_a = income_annual[-1] if income_annual else {}
    latest_inc_q = income_quarterly[-1] if income_quarterly else {}
    latest_bal = balance_quarterly[-1] if balance_quarterly else (balance_annual[-1] if balance_annual else {})
    latest_bal_a = balance_annual[-1] if balance_annual else latest_bal

    trailing_pe = _safe_float(info.get("trailingPE"), ndigits=2, lo=0.01, hi=2000.0)
    forward_pe = _safe_float(info.get("forwardPE"), ndigits=2, lo=0.01, hi=2000.0)
    pb = _safe_float(info.get("priceToBook"), ndigits=2, lo=0.01, hi=500.0)
    ps = _safe_float(info.get("priceToSalesTrailing12Months"), ndigits=2, lo=0.01, hi=500.0)
    ev_ebitda = _safe_float(info.get("enterpriseToEbitda"), ndigits=2, lo=-500.0, hi=1000.0)

    peg = _safe_float(info.get("trailingPegRatio"), ndigits=2, lo=-100.0, hi=100.0)
    if peg is None:
        peg = _safe_float(info.get("pegRatio"), ndigits=2, lo=-100.0, hi=100.0)

    div_yield_pct = _compute_div_yield_pct(info, current_price)

    def _info_pct(key: str, lo: float, hi: float) -> Optional[float]:
        raw = _safe_float(info.get(key))
        if raw is None:
            return None
        return _safe_float(raw * 100.0, ndigits=1, lo=lo, hi=hi)

    roe_pct = _info_pct("returnOnEquity", -500.0, 500.0)
    if roe_pct is None and latest_inc_a.get("net_income") is not None and latest_bal_a.get("equity"):
        eq = latest_bal_a["equity"]
        if eq > 0:
            roe_pct = _safe_float((latest_inc_a["net_income"] / eq) * 100.0, ndigits=1, lo=-500.0, hi=500.0)

    roa_pct = _info_pct("returnOnAssets", -200.0, 200.0)
    if roa_pct is None and latest_inc_a.get("net_income") is not None and latest_bal_a.get("total_assets"):
        ta = latest_bal_a["total_assets"]
        if ta > 0:
            roa_pct = _safe_float((latest_inc_a["net_income"] / ta) * 100.0, ndigits=1, lo=-200.0, hi=200.0)

    gross_margin_pct = _info_pct("grossMargins", -200.0, 100.0)
    if gross_margin_pct is None:
        gross_margin_pct = _safe_float(latest_inc_a.get("gross_margin_pct"), ndigits=1, lo=-200.0, hi=100.0)

    op_margin_pct = _info_pct("operatingMargins", -500.0, 100.0)
    if op_margin_pct is None:
        op_margin_pct = _safe_float(latest_inc_a.get("op_margin_pct"), ndigits=1, lo=-500.0, hi=100.0)

    net_margin_pct = _info_pct("profitMargins", -500.0, 200.0)
    if net_margin_pct is None:
        net_margin_pct = _safe_float(latest_inc_a.get("net_margin_pct"), ndigits=1, lo=-500.0, hi=200.0)

    rev_growth_pct = _info_pct("revenueGrowth", -100.0, 1000.0)
    if rev_growth_pct is None:
        rev_growth_pct = _safe_float(latest_inc_q.get("rev_yoy_pct"), ndigits=1, lo=-100.0, hi=1000.0)
    if rev_growth_pct is None:
        rev_growth_pct = _safe_float(latest_inc_a.get("rev_yoy_pct"), ndigits=1, lo=-100.0, hi=1000.0)

    earn_growth_pct = _info_pct("earningsGrowth", -500.0, 2000.0)
    if earn_growth_pct is None:
        earn_growth_pct = _info_pct("earningsQuarterlyGrowth", -500.0, 2000.0)
    if earn_growth_pct is None:
        earn_growth_pct = _safe_float(latest_inc_q.get("ni_yoy_pct"), ndigits=1, lo=-500.0, hi=2000.0)
    if earn_growth_pct is None:
        earn_growth_pct = _safe_float(latest_inc_a.get("ni_yoy_pct"), ndigits=1, lo=-500.0, hi=2000.0)

    # debt_to_equity: DECIMAL ratio (e.g. 1.52 means 1.52x Debt/Equity, NOT 152.0)
    debt_to_equity: Optional[float] = None
    raw_dte = _safe_float(info.get("debtToEquity"), lo=0.0, hi=10000.0)
    if raw_dte is not None:
        debt_to_equity = _safe_float(raw_dte / 100.0, ndigits=2, lo=0.0, hi=100.0)
    elif latest_bal.get("total_debt") is not None and latest_bal.get("equity") is not None and latest_bal["equity"] > 0:
        debt_to_equity = _safe_float(latest_bal["total_debt"] / latest_bal["equity"], ndigits=2, lo=0.0, hi=100.0)

    current_ratio = _safe_float(info.get("currentRatio"), ndigits=2, lo=0.0, hi=100.0)
    if current_ratio is None:
        current_ratio = _safe_float(latest_bal.get("current_ratio"), ndigits=2, lo=0.0, hi=100.0)

    market_cap = _safe_int(info.get("marketCap"), default=None, lo=1.0)

    return {
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "pb": pb,
        "ps": ps,
        "ev_ebitda": ev_ebitda,
        "peg": peg,
        "div_yield_pct": div_yield_pct,
        "roe_pct": roe_pct,
        "roa_pct": roa_pct,
        "gross_margin_pct": gross_margin_pct,
        "op_margin_pct": op_margin_pct,
        "net_margin_pct": net_margin_pct,
        "rev_growth_pct": rev_growth_pct,
        "earn_growth_pct": earn_growth_pct,
        "debt_to_equity": debt_to_equity,
        "current_ratio": current_ratio,
        "market_cap": market_cap,
    }


def _safe_yf_attr(t_obj: Any, attr: str) -> Any:
    try:
        return getattr(t_obj, attr)
    except Exception:
        return None


def build_stock_record_from_raw(
    meta: Dict[str, Any],
    info: Dict[str, Any],
    inc_a_df: Optional[pd.DataFrame],
    inc_q_df: Optional[pd.DataFrame],
    bal_a_df: Optional[pd.DataFrame],
    bal_q_df: Optional[pd.DataFrame],
    cf_a_df: Optional[pd.DataFrame],
    cf_q_df: Optional[pd.DataFrame],
    rec_df: Optional[pd.DataFrame],
    eh_df: Optional[pd.DataFrame],
    ed_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Pure transformation from raw yfinance structures into a canonical StockFinancialRecord."""
    info = info if isinstance(info, dict) else {}

    currency = (
        info.get("financialCurrency")
        or info.get("currency")
        or meta.get("currency")
        or ("HKD" if meta.get("region") == "HK" else "USD")
    )
    currency = str(currency).strip().upper()

    current_price = (
        _safe_float(info.get("currentPrice"), lo=1e-6)
        or _safe_float(info.get("regularMarketPrice"), lo=1e-6)
        or _safe_float(info.get("previousClose"), lo=1e-6)
        or _safe_float(meta.get("ref_price"), lo=1e-6)
    )

    inc_annual, rev_a_map = _extract_income_series(inc_a_df, "annual")
    inc_quarterly, rev_q_map = _extract_income_series(inc_q_df, "quarterly")

    bal_annual = _extract_balance_series(bal_a_df, "annual")
    bal_quarterly = _extract_balance_series(bal_q_df, "quarterly")

    cf_annual = _extract_cashflow_series(cf_a_df, "annual", rev_a_map)
    cf_quarterly = _extract_cashflow_series(cf_q_df, "quarterly", rev_q_map)

    ratios = _extract_ratios(
        info=info,
        current_price=current_price,
        income_annual=inc_annual,
        income_quarterly=inc_quarterly,
        balance_annual=bal_annual,
        balance_quarterly=bal_quarterly,
    )
    analyst = _extract_analyst(info=info, rec_df=rec_df, current_price=current_price)
    surprises = _extract_surprises(eh_df=eh_df, ed_df=ed_df)

    record: Dict[str, Any] = {
        "currency": currency,
        "dna": {"growth": 50, "moat": 50, "value": 50, "health": 50},
        "ratios": ratios,
        "analyst": analyst,
        "surprises": surprises,
        "income": {"annual": inc_annual, "quarterly": inc_quarterly},
        "balance": {"annual": bal_annual, "quarterly": bal_quarterly},
        "cashflow": {"annual": cf_annual, "quarterly": cf_quarterly},
        "insight_zh": "",
        "insight_en": "",
    }
    return record


def _record_has_signal(record: Dict[str, Any]) -> bool:
    """Return True if at least one meaningful financial ratio, statement, or analyst datapoint was fetched."""
    ratios = record.get("ratios") or {}
    if any(v is not None for v in ratios.values()):
        return True
    for stmt in ("income", "balance", "cashflow"):
        sec = record.get(stmt) or {}
        if sec.get("annual") or sec.get("quarterly"):
            return True
    analyst = record.get("analyst") or {}
    if analyst.get("target_mean") is not None or (analyst.get("opinions") or 0) > 0:
        return True
    return False


def fetch_one_stock(meta: Dict[str, Any], retries: int = 1) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Fetch deep financials for a single stock via yfinance with retry/backoff."""
    ticker = meta["ticker"]
    for attempt in range(retries + 1):
        try:
            t_obj = yf.Ticker(ticker)
            info = _safe_yf_attr(t_obj, "info") or {}
            inc_a = _safe_yf_attr(t_obj, "income_stmt")
            inc_q = _safe_yf_attr(t_obj, "quarterly_income_stmt")
            bal_a = _safe_yf_attr(t_obj, "balance_sheet")
            bal_q = _safe_yf_attr(t_obj, "quarterly_balance_sheet")
            cf_a = _safe_yf_attr(t_obj, "cashflow")
            cf_q = _safe_yf_attr(t_obj, "quarterly_cashflow")
            rec_df = _safe_yf_attr(t_obj, "recommendations_summary")
            eh_df = _safe_yf_attr(t_obj, "earnings_history")

            ed_df = None
            if eh_df is None or (isinstance(eh_df, pd.DataFrame) and eh_df.empty):
                ed_df = _safe_yf_attr(t_obj, "earnings_dates")

            record = build_stock_record_from_raw(
                meta=meta,
                info=info,
                inc_a_df=inc_a,
                inc_q_df=inc_q,
                bal_a_df=bal_a,
                bal_q_df=bal_q,
                cf_a_df=cf_a,
                cf_q_df=cf_q,
                rec_df=rec_df,
                eh_df=eh_df,
                ed_df=ed_df,
            )
            if _record_has_signal(record):
                return ticker, record
        except Exception:
            pass
        if attempt < retries:
            time.sleep(1.2 * (attempt + 1))

    return ticker, None


# ---------------------------------------------------------------------------
# 4-Pillar Regional DNA Scoring (0-100 ints)
# ---------------------------------------------------------------------------

def _piecewise_score(val: Optional[float], knots: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Piecewise linear interpolation used as fallback when regional sample size < 10."""
    if val is None or not math.isfinite(val):
        return None
    if val <= knots[0][0]:
        return float(knots[0][1])
    if val >= knots[-1][0]:
        return float(knots[-1][1])
    for i in range(len(knots) - 1):
        x0, y0 = knots[i]
        x1, y1 = knots[i + 1]
        if x0 <= val <= x1:
            if x1 == x0:
                return float(y1)
            ratio = (val - x0) / (x1 - x0)
            return float(y0 + ratio * (y1 - y0))
    return 50.0


ABS_KNOTS: Dict[str, List[Tuple[float, float]]] = {
    "rev_growth_pct": [(-25.0, 5.0), (-5.0, 25.0), (0.0, 40.0), (10.0, 65.0), (25.0, 85.0), (50.0, 98.0)],
    "earn_growth_pct": [(-40.0, 5.0), (-10.0, 25.0), (0.0, 40.0), (15.0, 65.0), (35.0, 85.0), (75.0, 98.0)],
    "multi_rev_yoy": [(-15.0, 8.0), (0.0, 38.0), (10.0, 65.0), (25.0, 86.0), (45.0, 98.0)],
    "gross_margin_pct": [(5.0, 10.0), (25.0, 40.0), (45.0, 68.0), (65.0, 88.0), (85.0, 98.0)],
    "op_margin_pct": [(-15.0, 8.0), (5.0, 35.0), (15.0, 60.0), (30.0, 85.0), (50.0, 98.0)],
    "roe_pct": [(-15.0, 8.0), (5.0, 35.0), (15.0, 62.0), (30.0, 84.0), (60.0, 96.0)],
    "fcf_margin_pct": [(-15.0, 8.0), (0.0, 32.0), (10.0, 60.0), (22.0, 84.0), (40.0, 98.0)],
    "forward_pe": [(6.0, 96.0), (14.0, 80.0), (22.0, 58.0), (32.0, 35.0), (55.0, 15.0), (90.0, 5.0)],
    "trailing_pe": [(8.0, 96.0), (16.0, 78.0), (26.0, 54.0), (40.0, 32.0), (70.0, 12.0), (110.0, 5.0)],
    "pb": [(0.8, 95.0), (2.5, 75.0), (5.0, 55.0), (12.0, 32.0), (35.0, 12.0), (60.0, 5.0)],
    "ev_ebitda": [(5.0, 96.0), (11.0, 78.0), (18.0, 55.0), (28.0, 32.0), (50.0, 10.0), (80.0, 5.0)],
    "peg": [(0.6, 95.0), (1.2, 76.0), (2.0, 52.0), (3.2, 28.0), (5.5, 10.0), (8.0, 5.0)],
    "debt_to_equity": [(0.0, 96.0), (0.4, 80.0), (1.0, 60.0), (2.0, 35.0), (4.0, 12.0), (7.0, 5.0)],
    "debt_to_asset_pct": [(15.0, 96.0), (40.0, 78.0), (60.0, 55.0), (80.0, 30.0), (95.0, 10.0)],
    "current_ratio": [(0.5, 15.0), (1.0, 48.0), (1.5, 72.0), (2.5, 90.0), (4.0, 96.0)],
}

DNA_PILLAR_SPECS: Dict[str, List[Tuple[str, float, bool]]] = {
    # (metric_key, weight, higher_is_better)
    "growth": [
        ("rev_growth_pct", 0.35, True),
        ("earn_growth_pct", 0.35, True),
        ("multi_rev_yoy", 0.30, True),
    ],
    "moat": [
        ("gross_margin_pct", 0.30, True),
        ("op_margin_pct", 0.25, True),
        ("roe_pct", 0.25, True),
        ("fcf_margin_pct", 0.20, True),
    ],
    "value": [
        ("forward_pe", 0.35, False),
        ("trailing_pe", 0.20, False),
        ("pb", 0.15, False),
        ("ev_ebitda", 0.20, False),
        ("peg", 0.10, False),
    ],
    "health": [
        ("debt_to_equity", 0.30, False),
        ("debt_to_asset_pct", 0.25, False),
        ("current_ratio", 0.25, True),
        ("fcf_margin_pct", 0.20, True),
    ],
}


def _latest_fcf_margin(rec: Dict[str, Any]) -> Optional[float]:
    cf = rec.get("cashflow") or {}
    for bucket in ("annual", "quarterly"):
        rows = cf.get(bucket) or []
        for row in reversed(rows):
            v = _safe_float(row.get("fcf_margin_pct"))
            if v is not None:
                return v
    return None


def _latest_debt_to_asset(rec: Dict[str, Any]) -> Optional[float]:
    bal = rec.get("balance") or {}
    for bucket in ("quarterly", "annual"):
        rows = bal.get(bucket) or []
        for row in reversed(rows):
            v = _safe_float(row.get("debt_to_asset_pct"), lo=0.0, hi=200.0)
            if v is not None:
                return v
    return None


def _multi_year_rev_yoy(rec: Dict[str, Any]) -> Optional[float]:
    inc = rec.get("income") or {}
    vals = [
        _safe_float(r.get("rev_yoy_pct"), lo=-100.0, hi=1000.0)
        for r in (inc.get("annual") or [])
    ]
    clean = [v for v in vals if v is not None]
    if not clean:
        return None
    return float(np.mean(clean))


def _extract_dna_metrics(rec: Dict[str, Any]) -> Dict[str, Optional[float]]:
    r = rec.get("ratios") or {}

    def _pos(key: str) -> Optional[float]:
        v = _safe_float(r.get(key))
        return v if (v is not None and v > 0) else None

    return {
        "rev_growth_pct": _safe_float(r.get("rev_growth_pct")),
        "earn_growth_pct": _safe_float(r.get("earn_growth_pct")),
        "multi_rev_yoy": _multi_year_rev_yoy(rec),
        "gross_margin_pct": _safe_float(r.get("gross_margin_pct")),
        "op_margin_pct": _safe_float(r.get("op_margin_pct")),
        "roe_pct": _safe_float(r.get("roe_pct")),
        "fcf_margin_pct": _latest_fcf_margin(rec),
        "forward_pe": _pos("forward_pe"),
        "trailing_pe": _pos("trailing_pe"),
        "pb": _pos("pb"),
        "ev_ebitda": _pos("ev_ebitda"),
        "peg": _pos("peg"),
        "debt_to_equity": _safe_float(r.get("debt_to_equity"), lo=0.0),
        "debt_to_asset_pct": _latest_debt_to_asset(rec),
        "current_ratio": _pos("current_ratio"),
    }


def compute_regional_dna_scores(
    stocks: Dict[str, Dict[str, Any]],
    region_map: Dict[str, str],
) -> None:
    """
    Compute 4-pillar DNA scores (growth, moat, value, health in [0, 100] ints) in-place.
    Uses regional cross-sectional percentile ranks (US and HK separately) when group >= 10,
    with absolute benchmark scoring fallback for small subset runs (< 10 tickers).
    """
    if not stocks:
        return

    rows: List[Dict[str, Any]] = []
    for tk, rec in stocks.items():
        m = _extract_dna_metrics(rec)
        m["ticker"] = tk
        m["region"] = _infer_region(tk, region_map.get(tk))
        rows.append(m)

    df = pd.DataFrame(rows)

    for reg, grp in df.groupby("region"):
        use_percentile = len(grp) >= 10
        metric_scores: Dict[str, pd.Series] = {}

        all_metrics: Dict[str, bool] = {}
        for specs in DNA_PILLAR_SPECS.values():
            for mkey, _, asc in specs:
                all_metrics[mkey] = asc

        for mkey, asc in all_metrics.items():
            s = pd.to_numeric(grp[mkey], errors="coerce")
            valid_count = int(s.notna().sum())
            if use_percentile and valid_count >= 5:
                metric_scores[mkey] = s.rank(pct=True, ascending=asc) * 100.0
            else:
                knots = ABS_KNOTS[mkey]
                metric_scores[mkey] = s.apply(lambda v: _piecewise_score(None if pd.isna(v) else float(v), knots))

        for idx in grp.index:
            tk = str(grp.at[idx, "ticker"])
            dna_out: Dict[str, int] = {}
            for pillar, specs in DNA_PILLAR_SPECS.items():
                weighted_sum = 0.0
                weight_total = 0.0
                for mkey, weight, _ in specs:
                    sc = metric_scores[mkey].at[idx]
                    if sc is not None and not pd.isna(sc) and math.isfinite(float(sc)):
                        weighted_sum += float(sc) * weight
                        weight_total += weight
                if weight_total > 0:
                    val = int(round(max(0.0, min(100.0, weighted_sum / weight_total))))
                else:
                    val = 50
                dna_out[pillar] = val
            stocks[tk]["dna"] = dna_out


# ---------------------------------------------------------------------------
# Deterministic Bilingual Insights (0 AI Tokens)
# ---------------------------------------------------------------------------

def generate_insights(rec: Dict[str, Any]) -> Tuple[str, str]:
    """
    Generate honest, crisp 1-2 sentence bilingual takeaways referencing actual numbers.
    Highlights both high-moat/cheap-valuation gems and high-PE/negative-ROE/high-debt risks.
    """
    r = rec.get("ratios") or {}
    a = rec.get("analyst") or {}
    dna = rec.get("dna") or {}

    gm = _safe_float(r.get("gross_margin_pct"))
    om = _safe_float(r.get("op_margin_pct"))
    nm = _safe_float(r.get("net_margin_pct"))
    roe = _safe_float(r.get("roe_pct"))
    rev_g = _safe_float(r.get("rev_growth_pct"))
    earn_g = _safe_float(r.get("earn_growth_pct"))
    fpe = _safe_float(r.get("forward_pe"))
    tpe = _safe_float(r.get("trailing_pe"))
    dte = _safe_float(r.get("debt_to_equity"))
    cr = _safe_float(r.get("current_ratio"))
    div_y = _safe_float(r.get("div_yield_pct"))
    fcf_m = _latest_fcf_margin(rec)
    upside = _safe_float(a.get("upside_pct"))
    opinions = _safe_int(a.get("opinions"), default=0) or 0

    strengths_zh: List[str] = []
    strengths_en: List[str] = []
    flags_zh: List[str] = []
    flags_en: List[str] = []

    # --- Strengths ---
    if gm is not None and gm >= 45.0:
        strengths_zh.append(f"毛利率 {gm:.1f}%")
        strengths_en.append(f"{gm:.1f}% gross margin")
    elif om is not None and om >= 22.0:
        strengths_zh.append(f"營業利潤率 {om:.1f}%")
        strengths_en.append(f"{om:.1f}% operating margin")

    if roe is not None and roe >= 20.0:
        strengths_zh.append(f"ROE {roe:.1f}%")
        strengths_en.append(f"{roe:.1f}% ROE")

    if rev_g is not None and rev_g >= 15.0:
        strengths_zh.append(f"營收年增 {rev_g:+.1f}%")
        strengths_en.append(f"{rev_g:+.1f}% revenue growth")
    elif earn_g is not None and earn_g >= 20.0:
        strengths_zh.append(f"獲利年增 {earn_g:+.1f}%")
        strengths_en.append(f"{earn_g:+.1f}% earnings growth")

    if fcf_m is not None and fcf_m >= 15.0:
        strengths_zh.append(f"自由現金流率 {fcf_m:.1f}%")
        strengths_en.append(f"{fcf_m:.1f}% FCF margin")

    if fpe is not None and 0 < fpe <= 15.0:
        strengths_zh.append(f"預估本益比僅 {fpe:.1f}x 具估值吸引力")
        strengths_en.append(f"attractive {fpe:.1f}x forward P/E")
    elif tpe is not None and 0 < tpe <= 14.0 and fpe is None:
        strengths_zh.append(f"本益比 {tpe:.1f}x 估值偏低")
        strengths_en.append(f"modest {tpe:.1f}x trailing P/E")

    if div_y is not None and div_y >= 3.5:
        strengths_zh.append(f"股息率 {div_y:.2f}%")
        strengths_en.append(f"{div_y:.2f}% dividend yield")

    if upside is not None and upside >= 15.0 and opinions >= 3:
        strengths_zh.append(f"分析師共識目標價潛在空間 +{upside:.1f}%")
        strengths_en.append(f"+{upside:.1f}% analyst consensus upside")

    if dte is not None and dte <= 0.35 and cr is not None and cr >= 1.5 and len(strengths_zh) < 2:
        strengths_zh.append(f"低負債比 {dte:.2f}x 與流動比率 {cr:.2f}x")
        strengths_en.append(f"solid balance sheet ({dte:.2f}x D/E, {cr:.2f}x current ratio)")

    # --- Warning Flags ---
    if roe is not None and roe < 0.0:
        flags_zh.append(f"ROE 為負 ({roe:.1f}%)")
        flags_en.append(f"negative ROE ({roe:.1f}%)")
    elif nm is not None and nm < 0.0:
        flags_zh.append(f"淨利率為負 ({nm:.1f}%)")
        flags_en.append(f"negative net margin ({nm:.1f}%)")

    if fpe is not None and (fpe >= 35.0 or (fpe >= 26.0 and (rev_g is None or rev_g < 15.0))):
        flags_zh.append(f"預估本益比 {fpe:.1f}x 偏高")
        flags_en.append(f"rich {fpe:.1f}x forward P/E")
    elif tpe is not None and tpe >= 45.0 and fpe is None:
        flags_zh.append(f"本益比 {tpe:.1f}x 偏高")
        flags_en.append(f"elevated {tpe:.1f}x trailing P/E")

    if dte is not None and dte >= 2.0:
        flags_zh.append(f"負債權益比 {dte:.2f}x 偏高")
        flags_en.append(f"elevated {dte:.2f}x debt/equity")

    if cr is not None and cr < 1.0:
        flags_zh.append(f"流動比率 {cr:.2f}x 偏緊")
        flags_en.append(f"tighter {cr:.2f}x current ratio")

    if rev_g is not None and rev_g <= -5.0:
        flags_zh.append(f"營收年減 {rev_g:.1f}%")
        flags_en.append(f"revenue contraction ({rev_g:.1f}%)")
    elif earn_g is not None and earn_g <= -15.0:
        flags_zh.append(f"獲利年減 {earn_g:.1f}%")
        flags_en.append(f"earnings pullback ({earn_g:.1f}%)")

    if fcf_m is not None and fcf_m < 0.0:
        flags_zh.append(f"自由現金流率為負 ({fcf_m:.1f}%)")
        flags_en.append(f"negative FCF margin ({fcf_m:.1f}%)")

    if upside is not None and upside <= -5.0 and opinions >= 3:
        flags_zh.append(f"現價高於分析師目標價 ({upside:.1f}%)")
        flags_en.append(f"trading above consensus target ({upside:.1f}%)")

    top_s_zh = strengths_zh[:3]
    top_s_en = strengths_en[:3]
    top_f_zh = flags_zh[:2]
    top_f_en = flags_en[:2]

    if top_s_zh and top_f_zh:
        zh = f"{'、'.join(top_s_zh)}展現基本面亮點；惟{'且'.join(top_f_zh)}，宜結合技術面買點操作。"
        en = f"Supported by {', '.join(top_s_en)}; watch {' and '.join(top_f_en)}, and time entries with technical confirmation."
        return zh, en

    if top_s_zh:
        zh = f"{'、'.join(top_s_zh)}展現紮實基本面與護城河優勢，適合搭配技術面突破或回踩買點佈局。"
        en = f"Strong fundamentals led by {', '.join(top_s_en)}; well-positioned when aligned with technical entry triggers."
        return zh, en

    if top_f_zh:
        zh = f"基本面承壓，須留意{'與'.join(top_f_zh)}；建議嚴控倉位並等待財報或技術面轉強。"
        en = f"Fundamental headwinds from {' and '.join(top_f_en)}; maintain strict risk control until trends improve."
        return zh, en

    # Balanced / sparse fallback (always non-empty & informative)
    g_sc = dna.get("growth", 50)
    m_sc = dna.get("moat", 50)
    v_sc = dna.get("value", 50)
    h_sc = dna.get("health", 50)
    snippets_zh: List[str] = []
    snippets_en: List[str] = []
    if fpe is not None:
        snippets_zh.append(f"預估本益比 {fpe:.1f}x")
        snippets_en.append(f"{fpe:.1f}x forward P/E")
    if gm is not None:
        snippets_zh.append(f"毛利率 {gm:.1f}%")
        snippets_en.append(f"{gm:.1f}% gross margin")
    if roe is not None:
        snippets_zh.append(f"ROE {roe:.1f}%")
        snippets_en.append(f"{roe:.1f}% ROE")

    if snippets_zh:
        zh = f"基本面整體表現均衡（{'、'.join(snippets_zh)}），四維 DNA 評分 成長 {g_sc}／護城河 {m_sc}／估值 {v_sc}／健康 {h_sc}，建議依技術面趨勢靈活操作。"
        en = f"Balanced fundamental profile ({', '.join(snippets_en)}) with DNA scores Growth {g_sc}, Moat {m_sc}, Value {v_sc}, Health {h_sc}; follow technical trend triggers."
    else:
        zh = f"財報揭露項目有限，四維 DNA 綜合評分 成長 {g_sc}／護城河 {m_sc}／估值 {v_sc}／健康 {h_sc}，宜以量價趨勢與風控紀律為主。"
        en = f"Limited standardized fundamental disclosures; DNA scores Growth {g_sc}, Moat {m_sc}, Value {v_sc}, Health {h_sc} — prioritize price action and risk management."
    return zh, en


# ---------------------------------------------------------------------------
# Cache Freshness & Record Schema Validator
# ---------------------------------------------------------------------------

def _is_valid_cached_record(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False
    return all(k in rec for k in REQUIRED_RECORD_KEYS)


def _is_cache_fresh(existing_payload: Dict[str, Any], now_hkt: datetime) -> bool:
    updated_iso = existing_payload.get("updated_at_iso")
    if not updated_iso or not isinstance(updated_iso, str):
        return False
    try:
        dt = datetime.fromisoformat(updated_iso)
        if dt.tzinfo is None:
            dt = HKT.localize(dt)
        return (now_hkt - dt) < timedelta(days=CACHE_DAYS)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main CLI Orchestration
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 7-day cached deep financial statements & 4-pillar DNA JSON via yfinance."
    )
    parser.add_argument("--force", action="store_true", help="Ignore 7-day cache and refetch targets.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N target tickers.")
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="Comma-separated subset of tickers to process (e.g. AAPL,0700.HK).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"ThreadPoolExecutor max workers (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline without writing data/financials_deep.json.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    now_hkt = datetime.now(HKT)

    universe = load_target_universe()
    if not universe:
        print("[FINANCIALS] Aborting: target universe is empty.")
        return

    meta_by_ticker = {m["ticker"]: m for m in universe}
    region_map = {m["ticker"]: m["region"] for m in universe}

    is_subset = False
    targets = list(universe)
    if args.tickers:
        is_subset = True
        requested = [t.strip() for t in args.tickers.split(",") if t.strip()]
        targets = []
        for tk in requested:
            if tk in meta_by_ticker:
                targets.append(meta_by_ticker[tk])
            else:
                reg = _infer_region(tk)
                cur = _infer_currency(tk, reg)
                m = {
                    "ticker": tk,
                    "region": reg,
                    "currency": cur,
                    "sector": "",
                    "name_en": tk,
                    "name_zh": tk,
                    "ref_price": None,
                }
                targets.append(m)
                region_map[tk] = reg
    if args.limit is not None and args.limit > 0:
        is_subset = True
        targets = targets[: args.limit]

    existing_payload = load_json(OUT_PATH, {})
    if not isinstance(existing_payload, dict):
        existing_payload = {}
    raw_cached = existing_payload.get("stocks", {})
    cached_stocks: Dict[str, Dict[str, Any]] = {
        tk: rec for tk, rec in raw_cached.items() if _is_valid_cached_record(rec)
    } if isinstance(raw_cached, dict) else {}

    cache_fresh = _is_cache_fresh(existing_payload, now_hkt) and not args.force

    if cache_fresh:
        to_fetch = [m for m in targets if m["ticker"] not in cached_stocks]
    else:
        to_fetch = list(targets)

    print(
        f"[FINANCIALS] Universe={len(universe)} | Targets={len(targets)} | "
        f"Cached={len(cached_stocks)} | CacheFresh={cache_fresh} | ToFetch={len(to_fetch)}"
    )

    if not to_fetch and cache_fresh and not args.dry_run:
        print(
            f"[FINANCIALS] All {len(targets)} target tickers are fresh (<{CACHE_DAYS}d, updated "
            f"{existing_payload.get('updated_at_hkt')}). Skipping network fetch."
        )
        return

    fetched_stocks: Dict[str, Dict[str, Any]] = {}
    failed_tickers: List[str] = []

    if to_fetch:
        workers = max(1, min(int(args.workers or DEFAULT_WORKERS), 12))
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(fetch_one_stock, m): m["ticker"] for m in to_fetch}
            for fut in as_completed(future_map):
                tk = future_map[fut]
                try:
                    _, rec = fut.result()
                except Exception:
                    rec = None
                if rec is not None:
                    fetched_stocks[tk] = rec
                else:
                    failed_tickers.append(tk)
        elapsed = time.time() - t0
        print(
            f"[FINANCIALS] Fetch complete in {elapsed:.1f}s: "
            f"ok={len(fetched_stocks)}/{len(to_fetch)}, failed={len(failed_tickers)}"
        )

    # Merge cached + fetched while preserving prior cache on individual ticker failure
    merged_stocks: Dict[str, Dict[str, Any]] = {}
    if is_subset and cached_stocks:
        merged_stocks.update(cached_stocks)
        for m in targets:
            tk = m["ticker"]
            if tk in fetched_stocks:
                merged_stocks[tk] = fetched_stocks[tk]
    else:
        target_order = [m["ticker"] for m in targets]
        for tk in target_order:
            if tk in fetched_stocks:
                merged_stocks[tk] = fetched_stocks[tk]
            elif tk in cached_stocks:
                merged_stocks[tk] = cached_stocks[tk]

    # Guard: NEVER overwrite existing data/financials_deep.json with empty output on offline/network failure
    if not merged_stocks:
        print("[FINANCIALS] Aborting save: 0 valid stock records available (existing file preserved).")
        return

    if to_fetch and not fetched_stocks and OUT_PATH.exists():
        print("[FINANCIALS] Offline/network failure: 0 new fetches succeeded; preserving existing cache untouched.")
        return

    # Recompute regional 4-pillar DNA scores & deterministic bilingual insights across merged universe
    compute_regional_dna_scores(merged_stocks, region_map)
    for tk, rec in merged_stocks.items():
        zh, en = generate_insights(rec)
        rec["insight_zh"] = zh
        rec["insight_en"] = en

    # Preserve cache timestamp if this was only an incremental fill on a fresh cache
    if cache_fresh and existing_payload.get("updated_at_iso") and existing_payload.get("updated_at_hkt"):
        out_iso = str(existing_payload["updated_at_iso"])
        out_hkt = str(existing_payload["updated_at_hkt"])
    else:
        out_iso = now_hkt.isoformat()
        out_hkt = now_hkt.strftime("%Y-%m-%d %H:%M HKT")

    payload = {
        "updated_at_hkt": out_hkt,
        "updated_at_iso": out_iso,
        "count": len(merged_stocks),
        "stocks": merged_stocks,
    }

    if args.dry_run:
        clean = _sanitize_json(payload)
        serialized = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"[FINANCIALS] DRY-RUN OK: {len(merged_stocks)} stocks, {len(serialized):,} bytes (not written).")
        return

    save_json_strict(OUT_PATH, payload)
    print(f"[FINANCIALS] Saved {len(merged_stocks)} stocks -> {OUT_PATH}")


if __name__ == "__main__":
    main()
