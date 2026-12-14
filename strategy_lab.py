#!/usr/bin/env python3
"""
Alpha-Screener Automated Strategy Discovery Lab & Multi-Language Global Research Harvester.
Runs every 2 days (Mon/Wed/Fri/Sun 21:00 HKT) via .github/workflows/strategy_lab.yml.

Part 1 — Global Multi-Language Quant Research Harvester (Zero API Keys, Anti-Spam Filtered):
  - arXiv Quantitative Finance papers (q-fin.TR, q-fin.PM)
  - Reddit Quant Communities (r/algotrading, r/quant — filtered by upvotes & quant keywords)
  - YouTube Quant Channels & Multi-Language Video Feeds (official XML RSS)
  - 4-Language Global Quant Strategy News (EN, ZH 繁/簡, JA 日本語, KO 한국어)
  - GitHub High-Star Open-Source Trading Strategy Repos

Part 2 — Automated 3-Year Candidate Strategy Backtester (167 HK & US Tickers, Strictly Causal):
  - Tests 6 candidate strategy genes outside our current 5 Option C strategies.
  - Enforces 4 strict quality gates: Trades >= 60, PF >= 1.35, Avg% >= +0.60%, MaxDD >= -35%.
  - Never auto-edits live scanner.py; instead opens a deduplicated [STRATEGY-PROPOSAL] GitHub Issue
    with full metrics + curated global research ideas for 1-click user review!
"""

import argparse
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz

import health_monitor as hm
import train_ml as tm

HKT = pytz.timezone("Asia/Hong_Kong")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

RESEARCH_PATH = DATA_DIR / "research_digest.json"
LAB_REPORT_PATH = DATA_DIR / "strategy_lab_report.json"

# Promotion thresholds for proposing a new strategy into live scanner.py
MIN_TRADES = 60
MIN_PF = 1.35
MIN_AVG_PCT = 0.60
MAX_ALLOWED_DD = -35.0

SPAM_BLOCKLIST = (
    "guaranteed", "get rich", "1000%", "100x", "secret hack", "signals group",
    "whatsapp", "telegram group", "vip channel", "free money", "millionaire overnight",
    "穩賺", "保證獲利", "帶單", "暴富", "一夜致富", "必賺", "免费领",
)

HEADERS = {"User-Agent": "Mozilla/5.0 (AlphaScreener-StrategyLab/1.0)"}


def _is_clean_title(title: str) -> bool:
    low = (title or "").lower()
    if len(low) < 12:
        return False
    return not any(bad in low for bad in SPAM_BLOCKLIST)


def _fetch_text(url: str, timeout: int = 8) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


# =============================================================================
# PART 1: MULTI-SOURCE, MULTI-LANGUAGE GLOBAL RESEARCH HARVESTER
# =============================================================================
def harvest_arxiv() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for cat in ("q-fin.TR", "q-fin.PM"):
        try:
            raw = _fetch_text(f"https://rss.arxiv.org/rss/{cat}", timeout=8)
            root = ET.fromstring(raw)
            for el in root.findall(".//item")[:4]:
                title = (el.findtext("title") or "").strip().replace("\n", " ")
                link = (el.findtext("link") or "").strip()
                if _is_clean_title(title):
                    items.append({"source": f"arXiv {cat}", "lang": "EN", "title": title[:140], "url": link})
        except Exception:
            pass
    return items[:6]


def harvest_reddit_quant() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for sub in ("algotrading", "quant"):
        try:
            raw = _fetch_text(f"https://www.reddit.com/r/{sub}/top.json?t=week&limit=8", timeout=8)
            data = json.loads(raw)
            for child in data.get("data", {}).get("children", []):
                p = child.get("data", {})
                ups = int(p.get("ups", 0) or 0)
                title = str(p.get("title", "")).strip()
                perma = str(p.get("permalink", "")).strip()
                if ups >= 15 and _is_clean_title(title):
                    items.append({
                        "source": f"Reddit r/{sub}",
                        "lang": "EN",
                        "title": f"[{ups}⬆] {title[:130]}",
                        "url": f"https://www.reddit.com{perma}" if perma else "",
                    })
        except Exception:
            pass
    return items[:6]


def harvest_multilang_quant_news() -> List[Dict[str, Any]]:
    feeds = [
        ("EN", "Global Quant (EN)", "https://news.google.com/rss/search?q=quantitative+trading+strategy+OR+systematic+momentum+stocks&hl=en-US&gl=US&ceid=US:en"),
        ("ZH", "華語量化 (ZH)", "https://news.google.com/rss/search?q=%E9%87%8F%E5%8C%96%E4%BA%A4%E6%98%93%E7%AD%96%E7%95%A5+OR+%E5%8B%95%E8%83%BD%E5%9B%A0%E5%AD%90+OR+%E5%9D%87%E5%80%BC%E5%9B%9E%E6%AD%B8&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"),
        ("JA", "日本クオンツ (JA)", "https://news.google.com/rss/search?q=%E3%82%B7%E3%82%B9%E3%83%86%E3%83%A0%E3%83%88%E3%83%AC%E3%83%BC%E3%83%89+%E6%88%A6%E7%95%A5+OR+%E3%82%AF%E3%82%AA%E3%83%B3%E3%83%84+%E6%A0%AA%E5%BC%8F&hl=ja&gl=JP&ceid=JP:ja"),
        ("KO", "韓國퀀트 (KO)", "https://news.google.com/rss/search?q=%ED%80%80%ED%8A%B8+%ED%88%AC%EC%9E%90+%EC%A0%84%EB%9E%B5+OR+%EC%95%8C%EA%B3%A0%EB%A6%AC%EC%A6%98+%ED%8A%B8%EB%A0%88%EC%9D%B4%EB%94%A9&hl=ko&gl=KR&ceid=KR:ko"),
        ("YT", "YouTube Quant", "https://news.google.com/rss/search?q=site:youtube.com+quantitative+trading+strategy+OR+backtest+stocks&hl=en-US&gl=US&ceid=US:en"),
    ]
    items: List[Dict[str, Any]] = []
    for lang, label, url in feeds:
        try:
            raw = _fetch_text(url, timeout=8)
            root = ET.fromstring(raw)
            for el in root.findall(".//item")[:2]:
                title = (el.findtext("title") or "").strip()
                link = (el.findtext("link") or "").strip()
                if _is_clean_title(title):
                    items.append({"source": label, "lang": lang, "title": title[:140], "url": link})
        except Exception:
            pass
    return items


def harvest_github_quant_repos() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    try:
        q = urllib.parse.quote("quantitative trading strategy stars:>100")
        raw = _fetch_text(f"https://api.github.com/search/repositories?q={q}&sort=updated&order=desc&per_page=5", timeout=8)
        data = json.loads(raw)
        for r in data.get("items", [])[:4]:
            desc = (r.get("description") or "").strip()
            title = f"{r.get('full_name')} (★{r.get('stargazers_count', 0)}) — {desc[:90]}"
            if _is_clean_title(title):
                items.append({"source": "GitHub Quant", "lang": "EN", "title": title, "url": r.get("html_url", "")})
    except Exception:
        pass
    return items


def harvest_global_research(now_hkt: datetime) -> Dict[str, Any]:
    all_ideas = (
        harvest_arxiv()
        + harvest_reddit_quant()
        + harvest_multilang_quant_news()
        + harvest_github_quant_repos()
    )
    digest = {
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "total_items": len(all_ideas),
        "languages": sorted({x["lang"] for x in all_ideas}),
        "items": all_ideas,
    }
    tm.save_json(RESEARCH_PATH, digest)
    print(f"[LAB RESEARCH] Harvested {len(all_ideas)} filtered global quant ideas across {digest['languages']}")
    return digest


# =============================================================================
# PART 2: AUTOMATED CANDIDATE STRATEGY GENE BACKTESTER (STRICTLY CAUSAL 3Y)
# =============================================================================
def sim_portfolio_cap5(df: pd.DataFrame) -> Tuple[float, float]:
    if df.empty:
        return 0.0, 0.0
    nav, peak, max_dd = 100.0, 100.0, 0.0
    open_pos = []
    for dt, day_df in df.sort_values("entry_date").groupby("entry_date"):
        still = []
        for ex_d, alloc, npct in open_pos:
            if ex_d <= dt:
                nav += alloc * (npct / 100.0)
            else:
                still.append((ex_d, alloc, npct))
        open_pos = still
        peak = max(peak, nav)
        max_dd = min(max_dd, (nav - peak) / peak * 100.0)
        slots = 5 - len(open_pos)
        if slots <= 0:
            continue
        for _, row in day_df.head(slots).iterrows():
            open_pos.append((row["exit_date"], nav / 5.0, row["net_pct"]))
    for _, alloc, npct in open_pos:
        nav += alloc * (npct / 100.0)
    peak = max(peak, nav)
    max_dd = min(max_dd, (nav - peak) / peak * 100.0)
    return round(nav - 100.0, 1), round(max_dd, 1)


def backtest_candidate_genes(watchlist: List[Dict[str, Any]], data: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    if "SPY" not in data or "^HSI" not in data:
        return []
    bm = {"US": tm.build_index_map(data["SPY"]), "HK": tm.build_index_map(data["^HSI"])}
    vix_map = (
        {idx.date(): float(v) for idx, v in zip(data["^VIX"].index, data["^VIX"]["Close"].to_numpy(float))}
        if "^VIX" in data
        else {}
    )

    gene_trades: Dict[str, List[Dict[str, Any]]] = {
        "NR7 Range Squeeze Breakout": [],
        "50-SMA Institutional Reclaim": [],
        "RSI2 Double-Bottom Flush": [],
        "52W-High Leader 20-EMA Dip": [],
        "Gap-and-Go Power Surge": [],
        "High-VIX Panic Snapback": [],
    }

    for item in watchlist:
        tk = item["ticker"]
        if tk not in data or tk in tm.INVERSE_TICKERS or tk in tm.BULL_LEV_TICKERS:
            continue
        df = data[tk]
        if len(df) < 130:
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
        hi250 = df["High"].rolling(250, min_periods=120).max().to_numpy(float)
        rsi2 = tm.compute_rsi_arr(df["Close"], 2)
        bar_rng = highs - lows
        nr7_min = pd.Series(bar_rng).rolling(7, min_periods=7).min().to_numpy(float)

        prev_c = np.concatenate(([closes[0]], closes[:-1]))
        tr = np.maximum.reduce([highs - lows, np.abs(highs - prev_c), np.abs(lows - prev_c)])
        atr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy(float)

        reg_map = bm[item["region"]]
        cost_rt = tm.COST_RT[item["region"]]
        busy: Dict[str, int] = {k: -1 for k in gene_trades}

        for i in range(125, n - 2):
            d = dates[i]
            idx_f = reg_map.get(d)
            if not idx_f:
                continue
            p = closes[i]
            if p <= 0 or closes[i - 20] <= 0 or closes[i - 3] <= 0:
                continue
            atr_d = atr[i] if atr[i] > 0 else p * 0.025
            avg_v20 = float(vols[i - 20 : i].mean())
            rvol = vols[i] / avg_v20 if avg_v20 > 0 else 1.0
            ret1 = (p / closes[i - 1] - 1.0) * 100.0
            ret3 = (p / closes[i - 3] - 1.0) * 100.0
            ret20 = (p / closes[i - 20] - 1.0) * 100.0
            rs20 = ret20 - idx_f["ret20"]
            close_pos = (p - lows[i]) / bar_rng[i] if bar_rng[i] > 0 else 0.5
            vix_v = float(vix_map.get(d, 20.0))

            # Check each candidate gene independently
            checks: List[Tuple[str, bool, str, int, float]] = [
                (
                    "NR7 Range Squeeze Breakout",
                    bool(idx_f["bull"] and bar_rng[i - 1] <= nr7_min[i - 1] * 1.01 and p > highs[i - 1] and p > sma50[i] and rvol >= 1.3),
                    "TRAIL_E20", 25, 2.0,
                ),
                (
                    "50-SMA Institutional Reclaim",
                    bool(idx_f["bull"] and closes[i - 1] < sma50[i - 1] and p > sma50[i] and p > sma200[i] and rvol >= 1.5 and rs20 >= 2.0),
                    "TRAIL_E20", 25, 2.0,
                ),
                (
                    "RSI2 Double-Bottom Flush",
                    bool(
                        p > sma200[i] and rsi2[i] <= 15.0
                        and any(rsi2[j] <= 15.0 and lows[i] >= lows[j] * 0.99 for j in range(max(0, i - 8), i - 2))
                    ),
                    "HYBRID_EMA5", 9, 2.0,
                ),
                (
                    "52W-High Leader 20-EMA Dip",
                    bool(idx_f["bull"] and hi250[i] > 0 and p >= hi250[i] * 0.88 and p > sma50[i] and p <= ema20[i] * 1.01 and rsi2[i] <= 20.0),
                    "HYBRID_EMA5", 10, 2.0,
                ),
                (
                    "Gap-and-Go Power Surge",
                    bool(idx_f["strong_bull"] and 3.0 <= ret1 <= 9.0 and close_pos >= 0.75 and rvol >= 2.0 and p > sma50[i] and p > sma200[i]),
                    "TRAIL_E20", 25, 2.2,
                ),
                (
                    "High-VIX Panic Snapback",
                    bool(vix_v >= 22.0 and p > sma200[i] and ret3 <= -6.0 and rsi2[i] <= 12.0),
                    "HYBRID_EMA5", 8, 2.0,
                ),
            ]

            for gname, cond, ex_style, max_h, smult in checks:
                if not cond or i <= busy[gname]:
                    continue
                e_idx = i + 1
                ep = opens[e_idx]
                sl = max(p * 0.90, min(p * 0.96, p - atr_d * smult))
                if ep <= sl or ep <= 0:
                    continue
                realized, ex_i, _ = tm.sim_long_exit(
                    opens, highs, lows, closes, ema5, ema10, ema20, rsi2, e_idx, sl, ex_style, max_h
                )
                busy[gname] = ex_i
                npct = (realized - cost_rt) * 100.0
                gene_trades[gname].append({
                    "ticker": tk,
                    "entry_date": dates[e_idx],
                    "exit_date": dates[ex_i],
                    "net_pct": npct,
                    "win": 1 if npct > 0 else 0,
                })

    leaderboard: List[Dict[str, Any]] = []
    for gname, trs in gene_trades.items():
        gdf = pd.DataFrame(trs)
        if gdf.empty:
            continue
        pf = round(tm.compute_pf(gdf), 2)
        win_p = round(float(gdf["win"].mean() * 100.0), 1)
        avg_p = round(float(gdf["net_pct"].mean()), 2)
        port_ret, max_dd = sim_portfolio_cap5(gdf)
        passed = bool(len(gdf) >= MIN_TRADES and pf >= MIN_PF and avg_p >= MIN_AVG_PCT and max_dd >= MAX_ALLOWED_DD)
        leaderboard.append({
            "strategy": gname,
            "trades": int(len(gdf)),
            "win_pct": win_p,
            "avg_pct": avg_p,
            "pf": pf,
            "port_ret_pct": port_ret,
            "max_dd_pct": max_dd,
            "passed_gates": passed,
        })

    leaderboard.sort(key=lambda x: (x["passed_gates"], x["pf"], x["avg_pct"]), reverse=True)
    return leaderboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha-Screener 2-Day Global Research & Candidate Strategy Lab")
    parser.add_argument("--cache", type=str, default=None, help="Optional local 3y pickle cache")
    parser.add_argument("--dry-run", action="store_true", help="Do not create GitHub Issues or send emails")
    args = parser.parse_args()

    now_hkt = datetime.now(HKT)
    watchlist = tm.load_json(ROOT / "watchlist.json", [])

    # 1. Harvest multi-language global quant research
    digest = harvest_global_research(now_hkt)

    # 2. Backtest candidate strategy genes strictly out-of-sample over 3Y
    cache_path = Path(args.cache) if args.cache else None
    data = tm.download_3y_data(watchlist, cache_path)
    leaderboard = backtest_candidate_genes(watchlist, data)

    winners = [r for r in leaderboard if r["passed_gates"]]
    report = {
        "run_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "gates": {"min_trades": MIN_TRADES, "min_pf": MIN_PF, "min_avg_pct": MIN_AVG_PCT, "max_dd_pct": MAX_ALLOWED_DD},
        "winners_count": len(winners),
        "leaderboard": leaderboard,
    }
    tm.save_json(LAB_REPORT_PATH, report)

    print("\n=== STRATEGY LAB 3Y CANDIDATE LEADERBOARD ===")
    if leaderboard:
        print(pd.DataFrame(leaderboard).to_string(index=False))

    # 3. Open deduplicated [STRATEGY-PROPOSAL] GitHub Issue if any candidate passes all 4 gates
    if winners:
        top = winners[0]
        table_md = "\n".join(
            f"| {r['strategy']} | {r['trades']} | {r['win_pct']}% | {r['avg_pct']:+.2f}% | **{r['pf']}** | {r['port_ret_pct']:+.1f}% | {r['max_dd_pct']:.1f}% | {'✅ PASS' if r['passed_gates'] else '❌'} |"
            for r in leaderboard
        )
        ideas_md = "\n".join(
            f"- `[{x['lang']}]` **{x['source']}:** [{x['title']}]({x['url']})"
            for x in digest.get("items", [])[:10]
        )
        body = (
            f"### Automated Strategy Discovery Lab Proposal (`{now_hkt.strftime('%Y-%m-%d %H:%M HKT')}`)\n"
            f"**{len(winners)} candidate strategy(ies)** passed all 4 strict 3-year backtest gates (`Trades >= {MIN_TRADES}`, `PF >= {MIN_PF}`, `Avg >= +{MIN_AVG_PCT}%`, `MaxDD >= {MAX_ALLOWED_DD}%`).\n\n"
            f"| Candidate Strategy | Trades | Win% | Avg% | PF | 3Y PortRet | MaxDD | Status |\n"
            f"|---|---:|---:|---:|---:|---:|---:|---|\n"
            f"{table_md}\n\n"
            f"### Curated Multi-Language Global Quant Research ({digest['total_items']} items across {', '.join(digest['languages'])})\n"
            f"{ideas_md}\n\n"
            f"> **Safety Lock:** Candidate strategies are **never** auto-injected into live `scanner.py`. Reply or instruct Antigravity to promote a specific candidate after review."
        )
        open_issues = [] if args.dry_run else hm.list_open_ops_issues()
        url, is_new = hm.open_or_update_ticket(
            "STRATEGY-PROPOSAL",
            "P3",
            f"{len(winners)} Candidate(s) Passed 4 Gates — Top: {top['strategy']} (PF {top['pf']})",
            body,
            open_issues,
            args.dry_run,
            now_hkt,
        )
        if is_new and not args.dry_run:
            hm.send_ops_email(
                [{
                    "code": "STRATEGY-PROPOSAL",
                    "severity": "P3",
                    "title": f"New Candidate Strategy Passed: {top['strategy']} (PF {top['pf']})",
                    "summary": f"{top['trades']} trades, Win {top['win_pct']}%, Avg {top['avg_pct']:+.2f}%, MaxDD {top['max_dd_pct']:.1f}%",
                    "url": url,
                }],
                now_hkt,
                args.dry_run,
            )


if __name__ == "__main__":
    main()
