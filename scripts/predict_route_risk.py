#!/usr/bin/env python3
"""
Compute route-aware risk for a shipment by sampling weather risk along the path
and combining it with news/geopolitical signals, then run the model prediction.

Example (Chennai -> Shanghai):
  python scripts/predict_route_risk.py \
    --start-lat 13.0827 --start-lon 80.2707 \
    --end-lat 31.2304 --end-lon 121.4737 \
    --news-name global --supplier-name "Chennai->Shanghai Shipment" --country India --tier "Tier 1"
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import sys
import statistics
import datetime as dt

import pandas as pd
import requests
from dotenv import load_dotenv

# repo root in path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from prediction_wrapper import get_predictor  # type: ignore
from scripts.route_utils import route_weather_risk  # type: ignore
from scripts.fetch_news_events import fetch_news as newsapi_fetch, simple_sentiment, keyword_risk_score  # type: ignore

DATA_DIR = Path("data/signals")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load .env so API keys like STORMGLASS_API_KEY are available without manual export
load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")


def read_latest_news_risk(name: str) -> float:
    path = DATA_DIR / f"news_{name}.csv"
    if not path.exists():
        return 15.0
    try:
        df = pd.read_csv(path)
        if df.empty:
            return 15.0
        last_date = df["date"].iloc[-1]
        sdf = df[df["date"] == last_date]
        if sdf.empty:
            sdf = df
        return float(sdf["geopolitical_risk"].mean())
    except Exception:
        return 15.0
def _region_for(lat: float, lon: float) -> Optional[str]:
    """Very simple region tagging by bounding boxes relevant to Indo-Pacific routes."""
    # Bay of Bengal
    if 5 <= lat <= 22 and 78 <= lon <= 97:
        return "Bay of Bengal"
    # Andaman Sea
    if 5 <= lat <= 15 and 92 <= lon <= 100:
        return "Andaman Sea"
    # South China Sea
    if 0 <= lat <= 25 and 100 <= lon <= 122:
        return "South China Sea"
    # East China Sea
    if 24 <= lat <= 34 and 122 <= lon <= 132:
        return "East China Sea"
    # Philippine Sea
    if 10 <= lat <= 25 and 120 <= lon <= 150:
        return "Philippine Sea"
    # Sea of Japan
    if 34 <= lat <= 52 and 128 <= lon <= 142:
        return "Sea of Japan"
    return None


def _region_news_risk(regions: List[str], from_days: int = 5, page_size: int = 20) -> Dict[str, float]:
    """Fetch NewsAPI articles per region and compute a 0-100 geopolitical risk per region."""
    out: Dict[str, float] = {}
    seen: set[str] = set()
    for reg in regions:
        if reg in seen:
            continue
        seen.add(reg)
        try:
            q = f"{reg} AND (port OR shipping OR supply chain OR conflict OR strike OR sanctions OR tension)"
            data = newsapi_fetch(q, from_days=from_days, page_size=page_size)
            articles = data.get("articles", [])
            if not articles:
                out[reg] = 0.0
                continue
            vals: List[float] = []
            for a in articles:
                title = a.get("title") or ""
                description = a.get("description") or ""
                content = a.get("content") or ""
                text = f"{title}. {description}. {content}"
                sent = simple_sentiment(text)
                kw = keyword_risk_score(text)
                geo = min(100.0, kw * 0.3 + sent * 20)
                vals.append(float(geo))
            out[reg] = float(round(sum(vals) / len(vals), 2)) if vals else 0.0
        except Exception:
            # Fallback silently if API error/rate limit
            out[reg] = 0.0
    return out


def _weighted_route_news_risk(waypoints: List[Tuple[float, float]], from_days: int = 5, page_size: int = 20) -> Dict[str, Any]:
    """Compute weighted geopolitical risk from NewsAPI per region along the route."""
    regions_seq: List[Optional[str]] = [_region_for(lat, lon) for lat, lon in waypoints]
    regions = [r for r in regions_seq if r]
    if not regions:
        return {"regions": [], "weighted_risk": 0.0, "by_region": {}}
    region_counts: Dict[str, int] = {}
    for r in regions:
        region_counts[r] = region_counts.get(r, 0) + 1
    by_region = _region_news_risk(list(region_counts.keys()), from_days=from_days, page_size=page_size)
    total_pts = sum(region_counts.values())
    weighted = 0.0
    for r, cnt in region_counts.items():
        weighted += by_region.get(r, 0.0) * (cnt / total_pts)
    return {"regions": list(region_counts.keys()), "weighted_risk": float(round(weighted, 2)), "by_region": by_region}


def _stormglass_marine_risk(lat: float, lon: float) -> Optional[float]:
    """Compute a simple marine risk from Stormglass (waveHeight, windGust, windSpeed, swellHeight).
    Returns None if no key or API error."""
    key = os.getenv("STORMGLASS_API_KEY")
    if not key:
        return None
    try:
        url = "https://api.stormglass.io/v2/weather/point"
        # Request next 24 hours window
        start = dt.datetime.utcnow()
        end = start + dt.timedelta(hours=24)
        params = {
            "lat": lat,
            "lng": lon,
            "params": "waveHeight,windGust,windSpeed,swellHeight",
            "source": "noaa",
            "start": start.replace(microsecond=0).isoformat() + "Z",
            "end": end.replace(microsecond=0).isoformat() + "Z",
        }
        try:
            t_s = float(os.getenv("STORMGLASS_TIMEOUT_S", "2.5"))
        except Exception:
            t_s = 2.5
        resp = requests.get(url, headers={"Authorization": key}, params=params, timeout=t_s)
        resp.raise_for_status()
        data = resp.json() or {}
        hours = data.get("hours", [])
        if not hours:
            return None
        wave_vals: List[float] = []
        gust_vals: List[float] = []
        wind_vals: List[float] = []
        swell_vals: List[float] = []
        for h in hours:
            v = h.get("waveHeight", {})
            if isinstance(v, dict) and "noaa" in v:
                wave_vals.append(float(v["noaa"]))
            v = h.get("windGust", {})
            if isinstance(v, dict) and "noaa" in v:
                gust_vals.append(float(v["noaa"]))
            v = h.get("windSpeed", {})
            if isinstance(v, dict) and "noaa" in v:
                wind_vals.append(float(v["noaa"]))
            v = h.get("swellHeight", {})
            if isinstance(v, dict) and "noaa" in v:
                swell_vals.append(float(v["noaa"]))
        def _avg(lst: List[float]) -> float:
            return statistics.fmean(lst) if lst else 0.0
        wave = _avg(wave_vals)        # meters
        gust = _avg(gust_vals)        # m/s
        wind = _avg(wind_vals)        # m/s
        swell = _avg(swell_vals)      # meters
        # Heuristic: emphasize waves and gusts; cap at 100
        wave_risk = min(45.0, wave * 15.0)            # 3 m -> 45
        gust_risk = min(30.0, gust * 3.0)             # 10 m/s -> 30
        wind_risk = min(15.0, wind * 1.5)             # 10 m/s -> 15
        swell_risk = min(10.0, swell * 5.0)           # 2 m -> 10
        return float(round(wave_risk + gust_risk + wind_risk + swell_risk, 2))
    except Exception:
        return None


# ------------------------ GDACS integration (no API key) ------------------------
def _gdacs_fetch_events() -> List[Dict[str, Any]]:
    url = "https://www.gdacs.org/gdacsapi/api/alerts/geteventlist"
    try:
        try:
            t_s = float(os.getenv("GDACS_TIMEOUT_S", "2.0"))
        except Exception:
            t_s = 2.0
        r = requests.get(url, timeout=t_s)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):
            # Some responses nest under 'features' or similar; normalize to list of dicts
            for k in ("events", "results", "features"):
                if k in data and isinstance(data[k], list):
                    return data[k]
            return []
        if isinstance(data, list):
            return data
        return []
    except Exception:
        return []


def _gdacs_event_coords(ev: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    for lat_key in ("lat", "latitude", "eventlatitude"):
        if lat_key in ev:
            lat = float(ev[lat_key])
            break
    else:
        return None
    for lon_key in ("lon", "longitude", "eventlongitude"):
        if lon_key in ev:
            lon = float(ev[lon_key])
            break
    else:
        return None
    return (lat, lon)


def _haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    import math
    R = 6371.0
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    return 2 * R * math.asin(min(1.0, math.sqrt(h)))


def _gdacs_hazard_risk(waypoints: List[Tuple[float, float]], lookback_days: int = 7) -> Dict[str, Any]:
    # Fetch and score hazards near route; return overall risk (0-30) and matched events
    events = _gdacs_fetch_events()
    if not events:
        return {"hazard_risk": 0.0, "matches": []}
    # Time window filtering if dates exist
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=lookback_days)
    matched: List[Dict[str, Any]] = []
    for ev in events:
        # Basic filters by level
        level = str(ev.get("alertlevel", ev.get("episodealertlevel", ""))).lower()
        if level not in ("green", "orange", "red"):
            continue
        coords = _gdacs_event_coords(ev)
        if not coords:
            continue
        # Distance score: within 300km strong, up to 800km diminishing
        min_dist = min((_haversine_km(coords, wp) for wp in waypoints), default=1e9)
        if min_dist > 800:
            continue
        # Date check (if fromdate provided)
        ok_time = True
        for k in ("fromdate", "pubdate", "updatedate"):
            if k in ev:
                try:
                    # GDACS dates often ISO-like
                    t = str(ev[k]).split(".")[0].replace("Z", "")
                    dt_obj = dt.datetime.fromisoformat(t)
                    ok_time = dt_obj >= cutoff
                    break
                except Exception:
                    ok_time = True
        if not ok_time:
            continue
        # Base risk by level
        base = 5 if level == "green" else 15 if level == "orange" else 30
        # Distance attenuation: linear 0-300km full, 300-800km scaled
        if min_dist <= 300:
            dist_factor = 1.0
        else:
            dist_factor = max(0.2, (800 - min_dist) / 500)
        risk = float(round(base * dist_factor, 2))
        matched.append({
            "eventtype": ev.get("eventtype", ""),
            "alertlevel": level,
            "lat": coords[0],
            "lon": coords[1],
            "min_distance_km": round(min_dist, 2),
            "risk": risk,
        })
    if not matched:
        return {"hazard_risk": 0.0, "matches": []}
    # Use max risk along route to capture worst hazard
    overall = float(round(max(m["risk"] for m in matched), 2))
    return {"hazard_risk": overall, "matches": matched}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start-lat", type=float, required=True)
    p.add_argument("--start-lon", type=float, required=True)
    p.add_argument("--end-lat", type=float, required=True)
    p.add_argument("--end-lon", type=float, required=True)
    p.add_argument("--spacing-km", type=float, default=250.0)
    p.add_argument("--days", type=int, default=1)
    p.add_argument("--news-name", type=str, default="global")
    p.add_argument("--supplier-name", type=str, default="Route Shipment")
    p.add_argument("--country", type=str, default="India")
    p.add_argument("--tier", type=str, default="Tier 1")
    # Optional feature tuning
    p.add_argument("--annual-volume", type=float, default=2_000_000)
    p.add_argument("--delivery-performance", type=float, default=85.0)
    p.add_argument("--quality-score", type=float, default=90.0)
    p.add_argument("--financial-health", type=float, default=78.0)
    p.add_argument("--lead-time", type=float, default=18.0)
    p.add_argument("--price-volatility", type=float, default=7.0)
    args = p.parse_args()

    # Compute route weather risk (average across waypoints)
    route = route_weather_risk(
        (args.start_lat, args.start_lon), (args.end_lat, args.end_lon), args.spacing_km, args.days
    )

    weather_risk = float(route.get("average_risk", 0.0))
    route_max = float(route.get("max_risk", weather_risk))
    route_distance = float(route.get("distance_km", 0.0))
    route_wp = int(route.get("waypoint_count", 0))
    # Build list of waypoints used inside route_utils response
    details = route.get("details", [])
    waypoints: List[Tuple[float, float]] = [(d.get("lat"), d.get("lon")) for d in details if isinstance(d, dict)]
    # Compute region-specific news risk along the route (fallback to latest global CSV if empty)
    region_news = _weighted_route_news_risk(waypoints, from_days=5, page_size=20)
    news_geo_risk = region_news.get("weighted_risk", 0.0)
    if not news_geo_risk or news_geo_risk == 0.0:
        news_geo_risk = read_latest_news_risk(args.news_name)

    # Stormglass marine risk (start/end average); blend into weather_risk if available
    marine_risk_vals: List[float] = []
    for lat, lon in [(args.start_lat, args.start_lon), (args.end_lat, args.end_lon)]:
        mr = _stormglass_marine_risk(lat, lon)
        if mr is not None:
            marine_risk_vals.append(mr)
    marine_risk = float(round(statistics.fmean(marine_risk_vals), 2)) if marine_risk_vals else None
    if marine_risk is not None:
        # Blend: 70% route weather, 30% marine
        weather_risk = float(round(0.7 * weather_risk + 0.3 * marine_risk, 2))

    # GDACS hazard risk near route; add as a bump to weather_risk (cap at 100)
    hazards = _gdacs_hazard_risk(waypoints, lookback_days=7)
    hazard_risk = float(hazards.get("hazard_risk", 0.0))
    if hazard_risk > 0:
        weather_risk = float(min(100.0, round(weather_risk + hazard_risk, 2)))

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
        "route_max_weather_risk": route_max,
        "route_distance_km": route_distance,
        "route_waypoint_count": float(route_wp),
        "lead_time": args.lead_time,
        "price_volatility": args.price_volatility,
    }

    predictor = get_predictor()
    result = predictor.predict_from_dict(payload)

    print(json.dumps({
        "route": {
            "start": {"lat": args.start_lat, "lon": args.start_lon},
            "end": {"lat": args.end_lat, "lon": args.end_lon},
            "spacing_km": args.spacing_km,
            "days": args.days,
            "waypoint_count": route_wp,
            "weather_risk_avg": weather_risk,
            "weather_risk_max": route_max,
            "distance_km": route_distance,
        },
        "news": {
            "regions": region_news.get("regions", []),
            "by_region": region_news.get("by_region", {}),
            "weighted_geopolitical_risk": news_geo_risk,
        },
        "marine": {
            "stormglass_risk": marine_risk,
        },
        "hazards": hazards,
        "input": payload,
        "result": result,
    }, indent=2))

    # Append to route predictions log
    out_csv = DATA_DIR / "predictions_routes.csv"
    exists = out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "supplier_name", "country", "tier", "start_lat", "start_lon", "end_lat", "end_lon",
                "waypoint_count", "weather_risk", "geopolitical_risk", "risk_score", "risk_category"
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow({
            "supplier_name": args.supplier_name,
            "country": args.country,
            "tier": args.tier,
            "start_lat": args.start_lat,
            "start_lon": args.start_lon,
            "end_lat": args.end_lat,
            "end_lon": args.end_lon,
            "waypoint_count": route.get("waypoint_count"),
            "weather_risk": weather_risk,
            "geopolitical_risk": round(news_geo_risk, 2),
            "risk_score": round(float(result.get("risk_score", 0.0)), 2),
            "risk_category": result.get("risk_category", "Unknown"),
        })


if __name__ == "__main__":
    main()
