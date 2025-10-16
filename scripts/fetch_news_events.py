#!/usr/bin/env python3
"""
Fetch global events/news from NewsAPI.org for supply chain risk keywords and write a CSV + JSON.
Requires NEWSAPI_KEY in environment.

Usage (Windows PowerShell):
  $env:NEWSAPI_KEY="<your key>"
  .\venv\Scripts\python.exe scripts\fetch_news_events.py --q "flood OR factory fire OR supply shortage OR geopolitical tension" --name global

It saves to data/signals/news_<name>.csv and appends if exists.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
from typing import Dict, Any, List

import requests

DATA_DIR = Path("data/signals")
DATA_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://newsapi.org/v2/everything"
DEFAULT_Q = "flood OR factory fire OR supply shortage OR geopolitical tension"

RISK_KEYWORDS = [
    "flood", "hurricane", "typhoon", "factory fire", "explosion", "strike", "shortage",
    "sanction", "conflict", "geopolitical", "port closure", "earthquake", "wildfire"
]


def simple_sentiment(text: str) -> float:
    text = (text or "").lower()
    # naive sentiment proxy: count risk keywords occurrences
    count = sum(text.count(k) for k in RISK_KEYWORDS)
    return float(min(1.0, count / 5.0))  # cap at 1.0


def keyword_risk_score(text: str) -> float:
    text = (text or "").lower()
    score = 0
    for k in RISK_KEYWORDS:
        if k in text:
            score += 5
    return float(min(100.0, score))


def fetch_news(query: str, from_days: int = 3, page_size: int = 50) -> Dict[str, Any]:
    key = os.getenv("NEWSAPI_KEY")
    if not key:
        raise RuntimeError("NEWSAPI_KEY env var is required for NewsAPI.org")

    from_date = (dt.date.today() - dt.timedelta(days=from_days)).isoformat()
    params = {
        "q": query,
        "from": from_date,
        "language": "en",
        "sortBy": "relevancy",
        "pageSize": page_size,
        "apiKey": key,
    }
    # Keep external call snappy; allow override
    try:
        timeout_s = float(os.getenv("NEWSAPI_TIMEOUT_S", "2.5"))
    except Exception:
        timeout_s = 2.5
    resp = requests.get(API_URL, params=params, timeout=timeout_s)
    resp.raise_for_status()
    return resp.json()


def append_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "date", "title", "source", "url", "sentiment", "keyword_risk", "geopolitical_risk"
            ],
        )
        if not exists:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", type=str, default=DEFAULT_Q)
    parser.add_argument("--name", type=str, default="global")
    parser.add_argument("--from_days", type=int, default=3)
    parser.add_argument("--page_size", type=int, default=50)
    args = parser.parse_args()

    data = fetch_news(args.q, args.from_days, args.page_size)
    articles = data.get("articles", [])

    today = dt.date.today().isoformat()
    rows: List[Dict[str, Any]] = []

    for a in articles:
        title = a.get("title") or ""
        description = a.get("description") or ""
        content = a.get("content") or ""
        text = f"{title}. {description}. {content}"

        sent = simple_sentiment(text)
        kw_risk = keyword_risk_score(text)
        # simple mapping: geopolitical_risk up to 30 points from keywords + 20 from sentiment
        geopolitical_risk = min(100.0, kw_risk * 0.3 + sent * 20)

        rows.append({
            "date": today,
            "title": title[:240],
            "source": (a.get("source") or {}).get("name", ""),
            "url": a.get("url", ""),
            "sentiment": round(sent, 3),
            "keyword_risk": round(kw_risk, 2),
            "geopolitical_risk": round(geopolitical_risk, 2),
        })

    out_csv = DATA_DIR / f"news_{args.name}.csv"
    append_csv(out_csv, rows)

    raw_path = DATA_DIR / f"news_{args.name}_{today}.json"
    raw_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Saved news metrics to {out_csv} ({len(rows)} rows)")
    print(f"Saved raw snapshot to {raw_path}")


if __name__ == "__main__":
    main()
