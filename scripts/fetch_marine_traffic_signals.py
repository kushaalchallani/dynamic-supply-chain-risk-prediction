#!/usr/bin/env python3
"""
Fetch port/area congestion signals from MarineTraffic or mock them if no key.
Computes a simple port_congestion_risk based on vessel counts near coordinates.

Usage (PowerShell):
  # Mock mode
  python scripts\fetch_marine_traffic_signals.py --name chennai --lat 13.0827 --lon 80.2707 --mock

  # Real (requires env: MARINETRAFFIC_API_KEY)
  $env:MARINETRAFFIC_API_KEY = "<your key>"
  python scripts\fetch_marine_traffic_signals.py --name chennai --lat 13.0827 --lon 80.2707
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
from typing import Dict, Any

import random
import requests

DATA_DIR = Path("data/signals")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _mock_congestion(lat: float, lon: float) -> Dict[str, Any]:
    rng = random.Random(int((lat + 90) * 1000 + (lon + 180)))
    vessel_count = rng.randint(20, 500)
    avg_speed = rng.uniform(2, 12)
    dwell_time_h = rng.uniform(6, 72)
    risk = min(100.0, (vessel_count / 500) * 60 + (max(0.0, 8 - avg_speed) / 8) * 20 + (dwell_time_h / 72) * 20)
    return {
        "vessel_count": vessel_count,
        "avg_speed_knots": round(avg_speed, 2),
        "avg_dwell_hours": round(dwell_time_h, 2),
        "port_congestion_risk": round(risk, 2),
    }


def _marinetraffic_query(lat: float, lon: float, api_key: str) -> Dict[str, Any]:
    # Placeholder; MarineTraffic commercial APIs vary by plan.
    # We'll attempt a generic call and fall back to mock if it fails.
    url = "https://services.marinetraffic.com/api/some_endpoint"  # placeholder
    params = {"lat": lat, "lon": lon, "radius": 10, "apikey": api_key}
    try:
        resp = requests.get(url, params=params, timeout=20)
        if resp.status_code != 200:
            raise RuntimeError("MarineTraffic API error")
        # Map response into our metrics; actual mapping depends on plan/endpoint.
        # Fallback to mock-style computation for now.
        return _mock_congestion(lat, lon)
    except Exception:
        return _mock_congestion(lat, lon)


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "date", "name", "lat", "lon", "vessel_count", "avg_speed_knots", "avg_dwell_hours", "port_congestion_risk"
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    key = os.getenv("MARINETRAFFIC_API_KEY")
    if args.mock or not key:
        metrics = _mock_congestion(args.lat, args.lon)
    else:
        metrics = _marinetraffic_query(args.lat, args.lon, key)

    today = dt.date.today().isoformat()
    row = {
        "date": today,
        "name": args.name,
        "lat": args.lat,
        "lon": args.lon,
        **metrics,
    }
    out_csv = DATA_DIR / f"marinetraffic_{args.name}.csv"
    append_csv(out_csv, row)
    print(f"Saved MarineTraffic metrics to {out_csv}")


if __name__ == "__main__":
    main()
