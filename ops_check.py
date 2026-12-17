#!/usr/bin/env python3
"""Lightweight GitHub Actions & Ops Ticket health checker for Alpha-Screener."""

import json
import sys
import urllib.request

REPO = "trumanlau/Alpha-Screener"


def fetch(url: str):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "AlphaScreener-OpsCheck/1.0",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    try:
        runs = fetch(f"https://api.github.com/repos/{REPO}/actions/runs?per_page=15").get("workflow_runs", [])
        raw_issues = fetch(f"https://api.github.com/repos/{REPO}/issues?state=open&labels=ops-ticket&per_page=10")
        # Ignore informational P3 research/evolution proposals so Auto-Healer only alerts on real outages/anomalies
        info_tags = ("[STRATEGY-PROPOSAL]", "[RSI-EVOLUTION]")
        issues = [i for i in raw_issues if not any(tag in str(i.get("title", "")) for tag in info_tags)]
    except Exception as exc:
        print(f"HEALTH: CHECK_ERROR ({exc})")
        return 0  # Non-fatal during offline smoke tests

    latest_by_wf = {}
    for r in runs:
        name = r.get("name", "")
        if name == "pages build and deployment":
            continue
        if name not in latest_by_wf and r.get("status") == "completed":
            latest_by_wf[name] = r

    failures = []
    for name, r in latest_by_wf.items():
        if r.get("conclusion") not in ("success", "skipped"):
            failures.append((name, r))

    if not failures and not issues:
        print("HEALTH: OK")
        for name, r in latest_by_wf.items():
            print(f"  [OK] {name} | {r['created_at']} | id={r['id']}")
        return 0

    print(f"HEALTH: ATTENTION ({len(failures)} failing workflows, {len(issues)} open ops tickets)")
    for name, r in failures:
        print(f"  [FAIL] {name} | {r['created_at']} | {r['conclusion']} | {r['html_url']}")
        try:
            jobs = fetch(r["jobs_url"]).get("jobs", [])
            for j in jobs:
                for s in j.get("steps", []):
                    if s.get("conclusion") not in ("success", "skipped", None):
                        print(f"     -> Failed step: {s['name']} ({s['conclusion']})")
        except Exception:
            pass
    for iss in issues:
        print(f"  [TICKET #{iss['number']}] {iss['title']} | {iss['html_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
