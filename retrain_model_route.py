#!/usr/bin/env python3
"""
Retrain a route-aware RandomForest model using synthetic data to demonstrate the
end-to-end pipeline with route features. Artifacts overwrite the existing ones so
the prediction wrapper and web app keep working.
"""
from __future__ import annotations
import random
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib

ART_MODEL_DIR = Path("artifacts/model_trainer")
ART_TRANSFORM_DIR = Path("artifacts/data_transformation")
ART_MODEL_DIR.mkdir(parents=True, exist_ok=True)
ART_TRANSFORM_DIR.mkdir(parents=True, exist_ok=True)


def generate_synthetic_route_dataset(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    np.random.seed(seed)

    countries = ["USA", "India", "Japan", "China", "Germany", "Singapore", "UAE", "Vietnam"]
    tiers = ["Tier 1", "Tier 2", "Tier 3"]

    rows: List[Dict[str, Any]] = []
    for _ in range(n):
        country = rng.choice(countries)
        tier = rng.choice(tiers)

        annual_volume = float(np.random.lognormal(mean=14, sigma=0.5))  # ~exp scale
        delivery_performance = float(np.clip(np.random.normal(88, 6), 60, 100))
        quality_score = float(np.clip(np.random.normal(90, 5), 70, 100))
        financial_health = float(np.clip(np.random.normal(75, 10), 30, 100))
        geopolitical_risk = float(np.clip(np.random.gamma(shape=2.0, scale=6.0), 0, 100))
        weather_risk_avg = float(np.clip(np.random.gamma(shape=2.0, scale=8.0), 0, 100))
        lead_time = float(np.clip(np.random.normal(20, 6), 5, 60))
        price_volatility = float(np.clip(np.random.normal(8, 3), 0, 30))

        # Route features
        route_distance_km = float(np.clip(np.random.normal(6000, 2500), 200, 20000))
        route_waypoint_count = int(max(2, int(route_distance_km // 400)))
        route_max_weather_risk = float(min(100.0, weather_risk_avg + np.random.uniform(5, 25)))

        # Synthetic label: higher with worse conditions
        risk = 0.0
        risk += (100 - delivery_performance) * 0.35
        risk += (100 - quality_score) * 0.15
        risk += (100 - financial_health) * 0.2
        risk += geopolitical_risk * 0.25
        risk += weather_risk_avg * 0.3
        risk += (route_max_weather_risk - weather_risk_avg) * 0.15
        risk += (lead_time - 15) * 0.7
        risk += (price_volatility) * 0.5
        risk += (route_distance_km / 1000.0) * 0.6
    # component_shortage_risk and port_congestion_risk removed per request
        # slight country/tier effects
        if country in ("India", "Vietnam", "China"):
            risk += 2.5
        if tier == "Tier 3":
            risk += 3.0
        # noise
        risk += np.random.normal(0, 3)
        risk = float(np.clip(risk, 0, 100))

        rows.append({
            "country": country,
            "supplier_tier": tier,
            "annual_volume": annual_volume,
            "delivery_performance": delivery_performance,
            "quality_score": quality_score,
            "financial_health": financial_health,
            "geopolitical_risk": geopolitical_risk,
            "weather_risk": weather_risk_avg,
            "route_max_weather_risk": route_max_weather_risk,
            "route_distance_km": route_distance_km,
            "route_waypoint_count": route_waypoint_count,
            "lead_time": lead_time,
            "price_volatility": price_volatility,
            "risk_score": risk,
        })

    return pd.DataFrame(rows)


def train_and_save(df: pd.DataFrame) -> None:
    country_le = LabelEncoder()
    tier_le = LabelEncoder()

    df["country_encoded"] = country_le.fit_transform(df["country"].astype(str))
    df["tier_encoded"] = tier_le.fit_transform(df["supplier_tier"].astype(str))

    feature_cols = [
        "annual_volume",
        "delivery_performance",
        "quality_score",
        "financial_health",
        "geopolitical_risk",
        "weather_risk",
        "route_max_weather_risk",
        "route_distance_km",
        "route_waypoint_count",
        "lead_time",
        "price_volatility",
        "country_encoded",
        "tier_encoded",
    ]

    X = df[feature_cols].copy()
    y = df["risk_score"].astype(float).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1, max_depth=12)
    model.fit(X_scaled, y)

    # Save artifacts
    joblib.dump(model, ART_MODEL_DIR / "trained_model.pkl")
    joblib.dump(scaler, ART_TRANSFORM_DIR / "preprocessor.pkl")
    joblib.dump(country_le, ART_TRANSFORM_DIR / "country_encoder.pkl")
    joblib.dump(tier_le, ART_TRANSFORM_DIR / "supplier_tier_encoder.pkl")
    joblib.dump(feature_cols, ART_TRANSFORM_DIR / "feature_columns.pkl")

    # Simple printouts
    print("Saved route-aware model and preprocessors.")
    print("Feature columns:", feature_cols)
    print("Country classes:", list(country_le.classes_))
    print("Tier classes:", list(tier_le.classes_))


def main():
    df = generate_synthetic_route_dataset()
    train_and_save(df)


if __name__ == "__main__":
    main()
