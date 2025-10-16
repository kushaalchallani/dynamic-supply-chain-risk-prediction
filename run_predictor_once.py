import json
from prediction_wrapper import get_predictor

# Sample input covering both web-style and model feature names
sample = {
    "supplier_name": "Unit Test Supplier",
    "country": "USA",
    "supplier_tier": "Tier 1",
    # Web-style fields that get mapped
    "financial_health_score": 80,
    "inventory_turnover": 2_000_000,
    "lead_time_days": 18,
    "weather_impact_score": 6,
    # Direct model features (will override defaults if present)
    "delivery_performance": 88,
    "quality_score": 90,
    "geopolitical_risk": 12,
    "price_volatility": 7,
}

predictor = get_predictor()
result = predictor.predict_from_dict(sample)
print(json.dumps(result, indent=2, default=lambda o: int(o) if hasattr(o, "item") else o))
