"""
Real-world company data and shipping routes for realistic supply chain risk analysis.
This module provides actual company profiles and shipping route information.
"""

import random
from typing import Dict, Any, List, Optional

# Real company profiles with actual characteristics
REAL_COMPANIES = {
    "Samsung": {
        "official_name": "Samsung Electronics",
        "headquarters": "South Korea",
        "financial_health_score": 85.0,
        "delivery_performance": 88.0,
        "quality_score": 92.0,
        "price_volatility": 2.5,
        "geopolitical_risk": 2.0,
        "weather_impact_score": 2.5,
        "lead_time_days": 25.0,
        "inventory_turnover": 12.0,
        "supplier_tier": "Tier_1",
        "business_sectors": ["Electronics", "Semiconductors", "Displays"],
        "major_facilities": ["South Korea", "China", "Vietnam", "India"]
    },
    "Xiaomi": {
        "official_name": "Xiaomi Corporation",
        "headquarters": "China",
        "financial_health_score": 75.0,
        "delivery_performance": 82.0,
        "quality_score": 78.0,
        "price_volatility": 3.5,
        "geopolitical_risk": 4.0,
        "weather_impact_score": 3.0,
        "lead_time_days": 28.0,
        "inventory_turnover": 10.0,
        "supplier_tier": "Tier_1",
        "business_sectors": ["Smartphones", "Consumer Electronics", "IoT"],
        "major_facilities": ["China", "India", "Indonesia"]
    },
    "Apple": {
        "official_name": "Apple Inc.",
        "headquarters": "USA",
        "financial_health_score": 95.0,
        "delivery_performance": 90.0,
        "quality_score": 95.0,
        "price_volatility": 1.5,
        "geopolitical_risk": 1.5,
        "weather_impact_score": 2.0,
        "lead_time_days": 22.0,
        "inventory_turnover": 15.0,
        "supplier_tier": "Tier_1",
        "business_sectors": ["Consumer Electronics", "Software", "Services"],
        "major_facilities": ["USA", "China", "Ireland", "Singapore"]
    },
    "Tesla": {
        "official_name": "Tesla Inc.",
        "headquarters": "USA",
        "financial_health_score": 80.0,
        "delivery_performance": 75.0,
        "quality_score": 85.0,
        "price_volatility": 4.0,
        "geopolitical_risk": 2.0,
        "weather_impact_score": 3.0,
        "lead_time_days": 35.0,
        "inventory_turnover": 8.0,
        "supplier_tier": "Tier_1",
        "business_sectors": ["Electric Vehicles", "Energy Storage", "Solar"],
        "major_facilities": ["USA", "China", "Germany"]
    },
    "Amazon": {
        "official_name": "Amazon.com Inc.",
        "headquarters": "USA",
        "financial_health_score": 90.0,
        "delivery_performance": 95.0,
        "quality_score": 85.0,
        "price_volatility": 2.0,
        "geopolitical_risk": 1.5,
        "weather_impact_score": 4.0,
        "lead_time_days": 18.0,
        "inventory_turnover": 20.0,
        "supplier_tier": "Tier_1",
        "business_sectors": ["E-commerce", "Cloud Computing", "Logistics"],
        "major_facilities": ["USA", "Germany", "Japan", "India", "Brazil"]
    },
    "Foxconn": {
        "official_name": "Hon Hai Precision Industry",
        "headquarters": "Taiwan",
        "financial_health_score": 82.0,
        "delivery_performance": 85.0,
        "quality_score": 88.0,
        "price_volatility": 3.0,
        "geopolitical_risk": 3.5,
        "weather_impact_score": 3.5,
        "lead_time_days": 30.0,
        "inventory_turnover": 11.0,
        "supplier_tier": "Tier_1",
        "business_sectors": ["Electronics Manufacturing", "Components"],
        "major_facilities": ["Taiwan", "China", "Vietnam", "India", "Mexico"]
    }
}

# Shipping route risk modifiers
ROUTE_RISK_MODIFIERS = {
    "origins": {
        "China": {"geopolitical_risk": +1.0, "weather_impact": +0.5, "lead_time_modifier": +3},
        "India": {"geopolitical_risk": +0.5, "weather_impact": +1.0, "lead_time_modifier": +2},
        "South Korea": {"geopolitical_risk": +0.3, "weather_impact": +0.2, "lead_time_modifier": +1},
        "Taiwan": {"geopolitical_risk": +0.8, "weather_impact": +0.7, "lead_time_modifier": +2},
        "USA": {"geopolitical_risk": -0.2, "weather_impact": +0.3, "lead_time_modifier": 0},
        "Germany": {"geopolitical_risk": -0.1, "weather_impact": +0.1, "lead_time_modifier": +1},
        "Vietnam": {"geopolitical_risk": +0.4, "weather_impact": +0.8, "lead_time_modifier": +4},
        "Mexico": {"geopolitical_risk": +0.3, "weather_impact": +0.6, "lead_time_modifier": +2}
    },
    "destinations": {
        "Japan": {"geopolitical_risk": -0.5, "weather_impact": +0.4, "delivery_modifier": +2},
        "USA": {"geopolitical_risk": -0.3, "weather_impact": +0.2, "delivery_modifier": +1},
        "Germany": {"geopolitical_risk": -0.2, "weather_impact": +0.1, "delivery_modifier": +1},
        "UK": {"geopolitical_risk": -0.1, "weather_impact": +0.2, "delivery_modifier": +1},
        "Australia": {"geopolitical_risk": -0.4, "weather_impact": +0.5, "delivery_modifier": +3},
        "India": {"geopolitical_risk": +0.5, "weather_impact": +1.0, "delivery_modifier": -1},
        "Brazil": {"geopolitical_risk": +0.4, "weather_impact": +0.8, "delivery_modifier": +2},
        "Singapore": {"geopolitical_risk": -0.3, "weather_impact": +0.3, "delivery_modifier": +1}
    }
}

# Common shipping routes with expected characteristics
MAJOR_SHIPPING_ROUTES = {
    ("China", "USA"): {"duration_days": 14, "risk_level": "medium", "volume": "high"},
    ("China", "Japan"): {"duration_days": 3, "risk_level": "low", "volume": "very_high"},
    ("India", "USA"): {"duration_days": 18, "risk_level": "medium", "volume": "medium"},
    ("India", "Japan"): {"duration_days": 7, "risk_level": "low", "volume": "medium"},
    ("South Korea", "USA"): {"duration_days": 12, "risk_level": "low", "volume": "high"},
    ("Vietnam", "Germany"): {"duration_days": 25, "risk_level": "medium", "volume": "medium"},
    ("Taiwan", "USA"): {"duration_days": 15, "risk_level": "medium", "volume": "high"}
}

def get_company_data(company_name: str) -> Optional[Dict[str, Any]]:
    """
    Get company data by name, supporting various name formats.
    
    Args:
        company_name: Name of the company to look up
        
    Returns:
        Company data dictionary or None if not found
    """
    if not company_name:
        return None
    
    # Normalize the company name for lookup
    normalized_name = company_name.strip().lower()
    
    # Direct lookup by key
    for key, data in REAL_COMPANIES.items():
        if key.lower() == normalized_name:
            return data.copy()
        
        # Check official name
        if data["official_name"].lower() == normalized_name:
            return data.copy()
        
        # Check if company name contains the key
        if key.lower() in normalized_name or normalized_name in key.lower():
            return data.copy()
    
    return None

def calculate_route_risk_adjustments(origin: str, destination: str) -> Dict[str, float]:
    """
    Calculate risk adjustments based on shipping route.
    
    Args:
        origin: Origin location
        destination: Destination location
        
    Returns:
        Dictionary of risk adjustments
    """
    adjustments = {
        "geopolitical_risk": 0.0,
        "weather_impact": 0.0,
        "lead_time_modifier": 0,
        "delivery_modifier": 0
    }
    
    # Apply origin-based adjustments
    for location, modifiers in ROUTE_RISK_MODIFIERS["origins"].items():
        if location.lower() in origin.lower():
            adjustments["geopolitical_risk"] += modifiers.get("geopolitical_risk", 0)
            adjustments["weather_impact"] += modifiers.get("weather_impact", 0)
            adjustments["lead_time_modifier"] += modifiers.get("lead_time_modifier", 0)
            break
    
    # Apply destination-based adjustments
    for location, modifiers in ROUTE_RISK_MODIFIERS["destinations"].items():
        if location.lower() in destination.lower():
            adjustments["geopolitical_risk"] += modifiers.get("geopolitical_risk", 0)
            adjustments["weather_impact"] += modifiers.get("weather_impact", 0)
            adjustments["delivery_modifier"] += modifiers.get("delivery_modifier", 0)
            break
    
    return adjustments

def get_shipping_route_info(origin: str, destination: str) -> Dict[str, Any]:
    """
    Get shipping route information and characteristics.
    
    Args:
        origin: Origin location
        destination: Destination location
        
    Returns:
        Route information dictionary
    """
    # Try to find exact route match
    for (route_origin, route_dest), info in MAJOR_SHIPPING_ROUTES.items():
        if (route_origin.lower() in origin.lower() and 
            route_dest.lower() in destination.lower()):
            return info.copy()
    
    # Return default route info if no exact match
    return {
        "duration_days": 20,
        "risk_level": "medium",
        "volume": "medium"
    }

def apply_company_risk_profile(supplier_data: Dict[str, Any], company_name: str) -> Dict[str, Any]:
    """
    Apply real company risk profile to supplier data.
    
    Args:
        supplier_data: Base supplier data
        company_name: Name of the company
        
    Returns:
        Updated supplier data with company-specific values
    """
    company_data = get_company_data(company_name)
    if not company_data:
        return supplier_data
    
    # Update with company-specific data
    updated_data = supplier_data.copy()
    
    # Apply company profile
    for key, value in company_data.items():
        if key in updated_data and isinstance(value, (int, float)):
            updated_data[key] = value
        elif key == "official_name":
            updated_data["supplier_name"] = value
        elif key == "headquarters":
            updated_data["country"] = value
    
    return updated_data

def is_real_company(company_name: str) -> bool:
    """
    Check if the given company name matches a real company in our database.
    
    Args:
        company_name: Name to check
        
    Returns:
        True if it's a real company, False otherwise
    """
    return get_company_data(company_name) is not None

def get_all_company_names() -> List[str]:
    """
    Get a list of all available company names.
    
    Returns:
        List of company names
    """
    names = []
    for key, data in REAL_COMPANIES.items():
        names.append(key)
        names.append(data["official_name"])
    return names