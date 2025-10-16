#!/usr/bin/env python3
"""
Fetch basic weather metrics from Open-Meteo (no API key required) and write a daily CSV.
Docs: https://open-meteo.com/

Usage (Windows PowerShell):
  .\venv\Scripts\python.exe scripts\fetch_weather_open_meteo.py --lat 35.6762 --lon 139.6503 --name Tokyo

It saves to data/signals/weather_<name>.csv and appends if exists.
"""

from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from typing import Dict, Any

import requests

DATA_DIR = Path("data/signals")
DATA_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_weather(lat: float, lon: float, days: int = 1) -> Dict[str, Any]:
    # Request extended hourly fields as per user-provided API example
    hourly_fields = [
        "temperature_2m",
        "precipitation",
        "cloudcover_high",
        "cloudcover_mid",
        "cloudcover_low",
        "surface_pressure",
        "pressure_msl",
        "visibility",
        "winddirection_180m",
        "soil_moisture_0_to_1cm",
        "soil_moisture_1_to_3cm",
        "direct_radiation",
        # Keep wind speed for risk heuristic even if not in example URL
        "windspeed_10m",
    ]

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": hourly_fields,
        "forecast_days": days,
        "timezone": "auto",
    }
    resp = requests.get(API_URL, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def compute_weather_risk(hourly: Dict[str, list]) -> float:
    temps = hourly.get("temperature_2m", [])
    precs = hourly.get("precipitation", [])
    winds = hourly.get("windspeed_10m", [])
    vis_list = hourly.get("visibility", [])
    c_high = hourly.get("cloudcover_high", [])
    c_mid = hourly.get("cloudcover_mid", [])
    c_low = hourly.get("cloudcover_low", [])
    direct_rad = hourly.get("direct_radiation", [])

    # Averages with guards
    avg_temp = (sum(temps) / len(temps)) if temps else 20.0
    avg_prec = (sum(precs) / len(precs)) if precs else 0.0
    avg_wind = (sum(winds) / len(winds)) if winds else 0.0
    avg_vis = (sum(vis_list) / len(vis_list)) if vis_list else None
    # Cloud covers are in %, average the available layers
    cloud_vals = []
    for arr in (c_high, c_mid, c_low):
        if arr:
            cloud_vals.append(sum(arr) / len(arr))
    avg_cloud = sum(cloud_vals) / len(cloud_vals) if cloud_vals else 0.0
    avg_rad = (sum(direct_rad) / len(direct_rad)) if direct_rad else 0.0

    # Heuristic components (0-100 scaled, capped)
    #  - temperature: farther from 20C -> higher risk (max 20)
    temp_risk = max(0.0, min(20.0, abs(avg_temp - 20.0) * 0.5))
    #  - precipitation increases risk (max 35)
    prec_risk = max(0.0, min(35.0, avg_prec * 2.0))
    #  - wind speed increases risk (max 20)
    wind_risk = max(0.0, min(20.0, avg_wind * 1.0))
    #  - lower visibility increases risk (assuming meters; below 20km is riskier). max 15
    vis_risk = 0.0
    if avg_vis is not None:
        # If visibility < 20,000 m add risk up to 15
        vis_risk = max(0.0, min(15.0, (20000.0 - avg_vis) / 1000.0))
    #  - high cloud cover indicates stormy/overcast conditions (max 10)
    cloud_risk = max(0.0, min(10.0, avg_cloud * 0.1))  # if avg_cloud is 100 -> 10 risk
    #  - direct radiation as a proxy for heat/sun intensity (max 10)
    rad_risk = max(0.0, min(10.0, avg_rad / 50.0))

    total = temp_risk + prec_risk + wind_risk + vis_risk + cloud_risk + rad_risk
    return float(round(min(100.0, total), 2))


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "date",
                "lat",
                "lon",
                "avg_temp",
                "avg_precip",
                "avg_wind",
                "avg_cloud_high",
                "avg_cloud_mid",
                "avg_cloud_low",
                "avg_visibility",
                "avg_surface_pressure",
                "avg_pressure_msl",
                "avg_wind_dir_180m",
                "avg_soil_moisture_0_1cm",
                "avg_soil_moisture_1_3cm",
                "avg_direct_radiation",
                "weather_risk",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--name", type=str, default="location")
    parser.add_argument("--days", type=int, default=1)
    args = parser.parse_args()

    data = fetch_weather(args.lat, args.lon, args.days)
    hourly = data.get("hourly", {})

    # Aggregate simple daily metrics (handle each list if present)
    def _avg(lst):
        return round(sum(lst) / len(lst), 2) if lst else 0.0

    temps = hourly.get("temperature_2m", [])
    precs = hourly.get("precipitation", [])
    winds = hourly.get("windspeed_10m", [])
    cloud_high = hourly.get("cloudcover_high", [])
    cloud_mid = hourly.get("cloudcover_mid", [])
    cloud_low = hourly.get("cloudcover_low", [])
    visibility = hourly.get("visibility", [])
    surface_pressure = hourly.get("surface_pressure", [])
    pressure_msl = hourly.get("pressure_msl", [])
    wind_dir_180m = hourly.get("winddirection_180m", [])
    soil_m_0_1 = hourly.get("soil_moisture_0_to_1cm", [])
    soil_m_1_3 = hourly.get("soil_moisture_1_to_3cm", [])
    direct_rad = hourly.get("direct_radiation", [])

    avg_temp = _avg(temps)
    avg_prec = _avg(precs)
    avg_wind = _avg(winds)
    avg_cloud_h = _avg(cloud_high)
    avg_cloud_m = _avg(cloud_mid)
    avg_cloud_l = _avg(cloud_low)
    avg_vis = _avg(visibility)
    avg_s_press = _avg(surface_pressure)
    avg_p_msl = _avg(pressure_msl)
    avg_wdir = _avg(wind_dir_180m)
    avg_soil_0_1 = _avg(soil_m_0_1)
    avg_soil_1_3 = _avg(soil_m_1_3)
    avg_rad = _avg(direct_rad)

    risk = compute_weather_risk(hourly)

    today = dt.date.today().isoformat()
    out_path = DATA_DIR / f"weather_{args.name}.csv"

    append_csv(out_path, {
        "date": today,
        "lat": args.lat,
        "lon": args.lon,
        "avg_temp": avg_temp,
        "avg_precip": avg_prec,
        "avg_wind": avg_wind,
        "avg_cloud_high": avg_cloud_h,
        "avg_cloud_mid": avg_cloud_m,
        "avg_cloud_low": avg_cloud_l,
        "avg_visibility": avg_vis,
        "avg_surface_pressure": avg_s_press,
        "avg_pressure_msl": avg_p_msl,
        "avg_wind_dir_180m": avg_wdir,
        "avg_soil_moisture_0_1cm": avg_soil_0_1,
        "avg_soil_moisture_1_3cm": avg_soil_1_3,
        "avg_direct_radiation": avg_rad,
        "weather_risk": risk,
    })

    # Also write raw JSON snapshot
    raw_path = DATA_DIR / f"weather_{args.name}_{today}.json"
    raw_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Saved weather metrics to {out_path}")
    print(f"Saved raw snapshot to {raw_path}")


if __name__ == "__main__":
    main()
