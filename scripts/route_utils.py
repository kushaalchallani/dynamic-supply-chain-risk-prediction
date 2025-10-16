#!/usr/bin/env python3
"""
Route utilities to sample waypoints between two coordinates and aggregate weather risk
along shipping paths using the existing Open-Meteo fetcher and heuristic.
"""
from __future__ import annotations
from typing import List, Tuple, Dict, Any
import math

import os
import requests

# Reuse the same API and fields as our weather fetcher
API_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_FIELDS = [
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
    "windspeed_10m",
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def sample_waypoints(start: Tuple[float, float], end: Tuple[float, float], spacing_km: float = 250.0) -> List[Tuple[float, float]]:
    """Linearly interpolate waypoints along great-circle approximation using straight interpolation on coords."""
    lat1, lon1 = start
    lat2, lon2 = end
    dist = haversine_km(lat1, lon1, lat2, lon2)
    n_segments = max(1, int(dist // spacing_km))
    points = []
    for i in range(n_segments + 1):
        t = i / n_segments if n_segments > 0 else 0
        lat = lat1 + (lat2 - lat1) * t
        lon = lon1 + (lon2 - lon1) * t
        points.append((lat, lon))
    return points


def fetch_hourly(lat: float, lon: float, days: int = 1) -> Dict[str, Any]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": HOURLY_FIELDS,
        "forecast_days": days,
        "timezone": "auto",
    }
    # Keep remote calls snappy; allow override via env
    try:
        timeout_s = float(os.getenv("OPEN_METEO_TIMEOUT_S", "2"))
    except Exception:
        timeout_s = 2.0
    try:
        resp = requests.get(API_URL, params=params, timeout=timeout_s)
        resp.raise_for_status()
        return resp.json().get("hourly", {})
    except Exception:
        # On timeout or error, return empty to continue with neutral risk
        return {}


def compute_weather_risk(hourly: Dict[str, list]) -> float:
    # Lightweight copy of the heuristic to avoid circular imports
    temps = hourly.get("temperature_2m", [])
    precs = hourly.get("precipitation", [])
    winds = hourly.get("windspeed_10m", [])
    vis_list = hourly.get("visibility", [])
    c_high = hourly.get("cloudcover_high", [])
    c_mid = hourly.get("cloudcover_mid", [])
    c_low = hourly.get("cloudcover_low", [])
    direct_rad = hourly.get("direct_radiation", [])

    avg_temp = (sum(temps) / len(temps)) if temps else 20.0
    avg_prec = (sum(precs) / len(precs)) if precs else 0.0
    avg_wind = (sum(winds) / len(winds)) if winds else 0.0
    avg_vis = (sum(vis_list) / len(vis_list)) if vis_list else None
    cloud_vals = []
    for arr in (c_high, c_mid, c_low):
        if arr:
            cloud_vals.append(sum(arr) / len(arr))
    avg_cloud = sum(cloud_vals) / len(cloud_vals) if cloud_vals else 0.0
    avg_rad = (sum(direct_rad) / len(direct_rad)) if direct_rad else 0.0

    temp_risk = max(0.0, min(20.0, abs(avg_temp - 20.0) * 0.5))
    prec_risk = max(0.0, min(35.0, avg_prec * 2.0))
    wind_risk = max(0.0, min(20.0, avg_wind * 1.0))
    vis_risk = 0.0
    if avg_vis is not None:
        vis_risk = max(0.0, min(15.0, (20000.0 - avg_vis) / 1000.0))
    cloud_risk = max(0.0, min(10.0, avg_cloud * 0.1))
    rad_risk = max(0.0, min(10.0, avg_rad / 50.0))

    total = temp_risk + prec_risk + wind_risk + vis_risk + cloud_risk + rad_risk
    return float(round(min(100.0, total), 2))


def route_weather_risk(start: Tuple[float, float], end: Tuple[float, float], spacing_km: float = 250.0, days: int = 1) -> Dict[str, Any]:
    """Compute aggregate weather risk along a route by sampling waypoints and aggregating statistics."""
    pts = sample_waypoints(start, end, spacing_km)
    risks: List[float] = []
    details: List[Dict[str, Any]] = []
    for lat, lon in pts:
        hourly = fetch_hourly(lat, lon, days)
        r = compute_weather_risk(hourly)
        risks.append(r)
        details.append({"lat": lat, "lon": lon, "risk": r})
    avg_risk = float(round(sum(risks) / len(risks), 2)) if risks else 0.0
    max_risk = float(round(max(risks), 2)) if risks else 0.0
    distance_km = float(round(haversine_km(start[0], start[1], end[0], end[1]), 2))
    return {
        "average_risk": avg_risk,
        "max_risk": max_risk,
        "distance_km": distance_km,
        "waypoint_count": len(pts),
        "details": details,
    }
