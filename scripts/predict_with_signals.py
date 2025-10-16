#!/usr/bin/env python3
"""
Combine fetched signals (Open-Meteo weather + NewsAPI events) and feed them into the model for a
single supplier prediction. No API server – just read CSV/JSON snapshots written by the fetch scripts.

Usage (Windows PowerShell):

  # 1) Fetch weather for a location (no key needed)
  .\venv\Scripts\python.exe scripts\fetch_weather_open_meteo.py --lat 35.6762 --lon 139.6503 --name Tokyo

  # 2) Fetch news with risk keywords (requires env: NEWSAPI_KEY)
  $env:NEWSAPI_KEY = "<your key>"
  .\venv\Scripts\python.exe scripts\fetch_news_events.py --q "flood OR factory fire OR supply shortage OR geopolitical tension" --name global

  # 3) Predict by combining latest signals
  .\venv\Scripts\python.exe scripts\predict_with_signals.py --location Tokyo --news-name global \
      --supplier-name "Tokyo Precision Co" --country Japan --tier "Tier 1"

Outputs: prints a JSON result and appends to data/signals/predictions_<location>.csv
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd

# local project imports
sys.path.append(str(Path(__file__).resolve().parents[1]))  # add repo root to path
from prediction_wrapper import get_predictor  # type: ignore

DATA_DIR = Path("data/signals")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def read_latest_weather(location: str) -> Optional[float]:
    path = DATA_DIR / f"weather_{location}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        return float(df.iloc[-1]["weather_risk"])  # latest row
    except Exception:
        return None


def read_latest_news_risk(name: str) -> Optional[float]:
    path = DATA_DIR / f"news_{name}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        # aggregate today's geopolitical_risk – use mean of latest day
        last_date = df["date"].iloc[-1]
        sdf = df[df["date"] == last_date]
        if sdf.empty:
            sdf = df
        return float(sdf["geopolitical_risk"].mean())
    except Exception:
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--location", required=True, help="Location name used when fetching weather (e.g., Tokyo)")
    p.add_argument("--news-name", default="global", help="News name used when fetching news")
    p.add_argument("--supplier-name", default="Signal-Driven Supplier")
    p.add_argument("--country", default="Japan")
    p.add_argument("--tier", default="Tier 1")
    # Optional base features (defaults are sensible)
    p.add_argument("--annual-volume", type=float, default=2_000_000)
    p.add_argument("--delivery-performance", type=float, default=85.0)
    p.add_argument("--quality-score", type=float, default=90.0)
    p.add_argument("--financial-health", type=float, default=78.0)
    p.add_argument("--lead-time", type=float, default=18.0)
    p.add_argument("--price-volatility", type=float, default=7.0)
    args = p.parse_args()

    # Read signals
    weather_risk = read_latest_weather(args.location)
    news_geo_risk = read_latest_news_risk(args.news_name)

    # Fall back if signals missing
    if weather_risk is None:
        weather_risk = 10.0
    if news_geo_risk is None:
        news_geo_risk = 15.0

    # Build model input
    payload: Dict[str, Any] = {
        "supplier_name": args.supplier_name,
        "country": args.country,
        "supplier_tier": args.tier,
        "annual_volume": args.annual_volume,
        "delivery_performance": args.delivery_performance,
        "quality_score": args.quality_score,
        "financial_health": args.financial_health,
        "geopolitical_risk": news_geo_risk,
        "weather_risk": weather_risk,
        "lead_time": args.lead_time,
        "price_volatility": args.price_volatility,
    }

    predictor = get_predictor()
    result = predictor.predict_from_dict(payload)

    # Print JSON to stdout
    print(json.dumps({
        "input": payload,
        "result": result,
    }, indent=2))

    # Append to CSV log
    out_csv = DATA_DIR / f"predictions_{args.location}.csv"
    exists = out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "supplier_name", "country", "tier", "weather_risk", "geopolitical_risk", "risk_score", "risk_category"
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow({
            "supplier_name": args.supplier_name,
            "country": args.country,
            "tier": args.tier,
            "weather_risk": round(weather_risk, 2),
            "geopolitical_risk": round(news_geo_risk, 2),
            "risk_score": round(float(result.get("risk_score", 0.0)), 2),
            "risk_category": result.get("risk_category", "Unknown"),
        })


if __name__ == "__main__":
    main()
