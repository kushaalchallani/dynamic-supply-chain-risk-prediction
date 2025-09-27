"""
Analysis services: supplier and route info extraction, route risk database, and
response shaping helpers used by the Flask app endpoints.

This module centralizes domain logic so `web_app.py` can stay focused on routing.
"""
from __future__ import annotations
from datetime import datetime
import hashlib
import random
import re
from typing import Any, Dict, Optional

# --- Public API ----------------------------------------------------------------

def extract_supplier_or_route(message: str) -> Dict[str, Any]:
    """Decide if message is route or supplier; return a normalized dict.
    Returns:
        {
            'success': bool,
            'analysis_type': 'route_risk_analysis' | 'supplier_analysis',
            'data': supplier_like_dict,
            'route_metadata': optional route metadata when route mode
        }
    """
    route_info = _extract_route_info(message)
    if route_info:
        return route_info
    return _extract_supplier_info(message)

# --- Internal helpers (extracted from web_app.py) ------------------------------

def _normalize_location(location: str) -> str:
    location = location.strip().title()
    mapping = {
        'Chennai': 'Chennai, India', 'Mumbai': 'Mumbai, India', 'Delhi': 'Delhi, India',
        'Bangalore': 'Bangalore, India', 'Tokyo': 'Tokyo, Japan', 'Osaka': 'Osaka, Japan',
        'Shanghai': 'Shanghai, China', 'Beijing': 'Beijing, China', 'Hong Kong': 'Hong Kong, China',
        'Singapore': 'Singapore', 'Bangkok': 'Bangkok, Thailand', 'Ho Chi Minh': 'Ho Chi Minh City, Vietnam',
        'Manila': 'Manila, Philippines', 'Seoul': 'Seoul, South Korea', 'Hamburg': 'Hamburg, Germany',
        'Rotterdam': 'Rotterdam, Netherlands', 'Long Beach': 'Long Beach, USA', 'Los Angeles': 'Los Angeles, USA',
        'New York': 'New York, USA', 'Japan': 'Tokyo, Japan', 'China': 'Shanghai, China', 'India': 'Mumbai, India',
        'Germany': 'Hamburg, Germany', 'USA': 'Los Angeles, USA', 'Thailand': 'Bangkok, Thailand',
        'Vietnam': 'Ho Chi Minh City, Vietnam'
    }
    return mapping.get(location, location)


def _extract_route_info(message: str) -> Optional[Dict[str, Any]]:
    message_lower = message.lower()
    patterns = [
        r'(?:from|ship from|shipping from|send from)\s+([a-zA-Z\s]+?)\s+(?:to|into)\s+([a-zA-Z\s]+)',
        r'([a-zA-Z\s]+?)\s+(?:to|->|→)\s+([a-zA-Z\s]+?)(?:\s|$)',
        r'route\s+([a-zA-Z\s]+?)\s+(?:to|->|→)\s+([a-zA-Z\s]+)',
        r'(?:between|from)\s+([a-zA-Z\s]+?)\s+(?:and|to)\s+([a-zA-Z\s]+)',
    ]
    origin = destination = None
    for pattern in patterns:
        m = re.search(pattern, message_lower)
        if m:
            origin = m.group(1).strip()
            destination = m.group(2).strip()
            break
    if not origin or not destination:
        return None
    origin = _normalize_location(origin)
    destination = _normalize_location(destination)
    route_data = _calculate_route_risks(origin, destination)
    supplier_like = {
        'supplier_id': _generate_route_id(origin, destination),
        'supplier_name': f'Route: {origin} → {destination}',
        'country': _destination_country(destination),
        'supplier_tier': 'Tier_1',
        'financial_health_score': route_data['economic_stability'],
        'delivery_performance': route_data['transit_reliability'],
        'quality_score': route_data['infrastructure_quality'],
        'price_volatility': route_data['cost_volatility'],
        'geopolitical_risk': route_data['geopolitical_risk'],
        'weather_impact_score': route_data['weather_risk'],
        'lead_time_days': route_data['transit_time'],
        'inventory_turnover': route_data['frequency_score']
    }
    meta = {
        'is_route_analysis': True,
        'origin': origin,
        'destination': destination,
        'distance_km': route_data['distance'],
        'primary_shipping_mode': route_data['shipping_mode'],
        'major_ports': route_data['major_ports'],
        'alternative_routes': route_data['alternative_routes'],
        'seasonal_factors': route_data['seasonal_factors'],
        'documentation_requirements': route_data['documentation'],
        'estimated_cost_range': route_data['cost_range']
    }
    return {'success': True, 'data': supplier_like, 'route_metadata': meta, 'analysis_type': 'route_risk_analysis'}


def _extract_supplier_info(message: str) -> Dict[str, Any]:
    # defaults
    supplier = {
        'supplier_id': _generate_supplier_id(),
        'supplier_name': 'Unknown Company',
        'country': 'USA',
        'supplier_tier': 'Tier_2',
        'financial_health_score': 60.0,
        'delivery_performance': 75.0,
        'quality_score': 80.0,
        'price_volatility': 3.0,
        'geopolitical_risk': 3.0,
        'weather_impact_score': 3.0,
        'lead_time_days': 30.0,
        'inventory_turnover': 8.0
    }
    ml = message.lower()
    name_patterns = [
        r'(?:analyze|evaluate|check|assess)\s+([A-Z][a-zA-Z0-9\s&\.-]+?)(?:\s+from|\s+in|\s+,)',
        r'^([A-Z][a-zA-Z0-9\s&\.-]+?)(?:\s+from|\s+in|\s+,)',
        r'company\s+([A-Z][a-zA-Z0-9\s&\.-]+)',
        r'supplier\s+([A-Z][a-zA-Z0-9\s&\.-]+)'
    ]
    for p in name_patterns:
        m = re.search(p, message)
        if m:
            supplier['supplier_name'] = m.group(1).strip()
            break
    countries = {
        'china': 'China','germany': 'Germany','india': 'India','usa': 'USA','japan': 'Japan',
        'south korea': 'South Korea','korea': 'South Korea','mexico': 'Mexico','brazil': 'Brazil',
        'vietnam': 'Vietnam','thailand': 'Thailand','malaysia': 'Malaysia','singapore': 'Singapore'
    }
    for key, val in countries.items():
        if key in ml:
            supplier['country'] = val
            break
    if 'tier 1' in ml or 'tier-1' in ml or 'primary' in ml:
        supplier['supplier_tier'] = 'Tier_1'
    elif 'tier 3' in ml or 'tier-3' in ml or 'sub' in ml:
        supplier['supplier_tier'] = 'Tier_3'
    # indicators
    indicators = {
        'excellent financials': 95,'strong finances': 90,'good finances': 80,'stable finances': 75,
        'financial issues': 40,'financial problems': 30,'bankruptcy': 15,'poor finances': 25,
        'financially stable': 80,'financially strong': 85,'cash flow issues': 35,
        'excellent quality': 95,'high quality': 90,'good quality': 85,'decent quality': 75,
        'quality issues': 50,'poor quality': 30,'quality problems': 40,'defective': 25,
        'excellent delivery': 95,'reliable delivery': 90,'good delivery': 85,'on time': 85,
        'delivery issues': 50,'late deliveries': 40,'delivery problems': 45,'unreliable': 35,
        'always late': 25,'never on time': 30,'prompt delivery': 90,
        'excellent performance': 90,'good performance': 80,'poor performance': 40,
        'reliable': 85,'unreliable': 35,'consistent': 80,'inconsistent': 45
    }
    for indicator, score in indicators.items():
        if indicator in ml:
            if 'financial' in indicator:
                supplier['financial_health_score'] = score
            elif 'quality' in indicator:
                supplier['quality_score'] = score
            elif 'delivery' in indicator or 'time' in indicator:
                supplier['delivery_performance'] = score
    # risk factors
    if any(k in ml for k in ['political', 'unstable region', 'sanctions', 'trade war', 'political risk']):
        supplier['geopolitical_risk'] = 8.0 if 'high' in ml else 6.5
    if any(k in ml for k in ['weather', 'climate', 'hurricane', 'flood', 'drought', 'natural disaster']):
        supplier['weather_impact_score'] = 7.0
    if any(k in ml for k in ['expensive', 'cheap', 'price volatility', 'cost fluctuation', 'pricing issues']):
        supplier['price_volatility'] = 6.0
    # sentiment tweak
    negative = ['bad','poor','terrible','awful','horrible','issues','problems','concerns']
    positive = ['excellent','great','amazing','outstanding','perfect','reliable','consistent']
    neg_count = sum(1 for w in negative if w in ml)
    pos_count = sum(1 for w in positive if w in ml)
    if neg_count > pos_count:
        adj = -10 * (neg_count - pos_count)
        supplier['financial_health_score'] = max(10, supplier['financial_health_score'] + adj)
        supplier['delivery_performance'] = max(10, supplier['delivery_performance'] + adj)
        supplier['quality_score'] = max(10, supplier['quality_score'] + adj)
    elif pos_count > neg_count:
        adj = 10 * (pos_count - neg_count)
        supplier['financial_health_score'] = min(100, supplier['financial_health_score'] + adj)
        supplier['delivery_performance'] = min(100, supplier['delivery_performance'] + adj)
        supplier['quality_score'] = min(100, supplier['quality_score'] + adj)
    if supplier['country'] in ['China','India']:
        supplier['geopolitical_risk'] += 2.0
        supplier['weather_impact_score'] += 1.0
    return {
        'success': True,
        'data': supplier,
        'analysis_type': 'supplier_analysis',
        'extracted_info': {
            'company': supplier['supplier_name'],
            'location': supplier['country'],
            'tier': supplier['supplier_tier'],
            'sentiment': 'positive' if pos_count > neg_count else 'negative' if neg_count > pos_count else 'neutral'
        }
    }

# --- Misc helpers (subset) -----------------------------------------------------

def _generate_supplier_id() -> str:
    return f"SUP_{random.randint(1000, 9999)}"


def _generate_route_id(origin: str, destination: str) -> str:
    route_string = f"{origin}_{destination}_{datetime.now().strftime('%Y%m%d')}"
    return f"ROUTE_{hashlib.md5(route_string.encode()).hexdigest()[:6].upper()}"


def _destination_country(destination: str) -> str:
    for country in ['India','Japan','China','Germany','USA','Singapore','Thailand','Vietnam']:
        if country in destination:
            return country
    return 'Unknown'


def _get_country(location: str) -> str:
    for country in ['India','Japan','China','Germany','USA','Singapore','Thailand','Vietnam']:
        if country in location:
            return country
    return location.split(',')[-1].strip() if ',' in location else 'Unknown'


def _estimate_distance(origin: str, destination: str) -> int:
    matrix = {
        'Chennai, India_Tokyo, Japan': 5950,
        'Chennai, India_Shanghai, China': 3200,
        'Mumbai, India_Tokyo, Japan': 6200,
        'Mumbai, India_Singapore': 3900,
        'Singapore_Tokyo, Japan': 5300,
        'Shanghai, China_Los Angeles, USA': 11000,
        'Tokyo, Japan_Los Angeles, USA': 8800,
        'Hamburg, Germany_New York, USA': 6100
    }
    key1 = f"{origin}_{destination}"
    key2 = f"{destination}_{origin}"
    return matrix.get(key1) or matrix.get(key2) or 5000


def _calculate_route_risks(origin: str, destination: str) -> Dict[str, Any]:
    db = _route_risk_db()
    key = f"{origin}_{destination}"
    if key in db:
        return db[key]
    origin_country = _get_country(origin)
    dest_country = _get_country(destination)
    distance = _estimate_distance(origin, destination)
    return {
        'distance': distance,
        'transit_time': max(7, distance / 500),
        'transit_reliability': _country_reliability(origin_country, dest_country),
        'infrastructure_quality': _infra_score(origin_country, dest_country),
        'economic_stability': _economic_stability(origin_country, dest_country),
        'geopolitical_risk': _geopolitical_risk(origin_country, dest_country),
        'weather_risk': _weather_risk(origin, destination),
        'cost_volatility': _cost_volatility(origin_country, dest_country),
        'frequency_score': _trade_frequency(origin_country, dest_country),
        'shipping_mode': 'Sea' if distance > 1000 else 'Air/Land',
        'major_ports': _major_ports(origin, destination),
        'alternative_routes': _alternative_routes(origin, destination),
        'seasonal_factors': _seasonal_factors(origin, destination),
        'documentation': _documentation_requirements(origin_country, dest_country),
        'cost_range': _estimate_shipping_cost(distance, origin_country, dest_country)
    }


def _route_risk_db() -> Dict[str, Any]:
    return {
        'Chennai, India_Tokyo, Japan': {
            'distance': 5950,
            'transit_time': 14,
            'transit_reliability': 78,
            'infrastructure_quality': 80,
            'economic_stability': 80,
            'geopolitical_risk': 3.25,
            'weather_risk': 6.0,
            'cost_volatility': 4.25,
            'frequency_score': 8.5,
            'shipping_mode': 'Sea',
            'major_ports': ['Chennai Port', 'Tokyo Port'],
            'alternative_routes': ['Direct Route', 'Via Singapore', 'Via Hong Kong', 'Air Freight'],
            'seasonal_factors': {
                'monsoon_risk': 'June-September (High)',
                'typhoon_risk': 'May-October (Medium)',
                'optimal_season': 'November-April'
            },
            'documentation': ['Commercial Invoice', 'Bill of Lading', 'Certificate of Origin', 'Phytosanitary Certificate'],
            'cost_range': {'min_cost_usd': 3500, 'max_cost_usd': 5200, 'currency': 'USD', 'unit': 'per TEU'}
        }
    }


def _country_reliability(o: str, d: str) -> float:
    scores = {'India': 70,'Japan': 95,'China': 75,'Germany': 92,'USA': 88,'Singapore': 90,'Thailand': 78,'Vietnam': 65}
    return (scores.get(o, 70) + scores.get(d, 70)) / 2


def _infra_score(o: str, d: str) -> float:
    scores = {'India': 65,'Japan': 95,'China': 82,'Germany': 93,'USA': 85,'Singapore': 98,'Thailand': 72,'Vietnam': 58}
    return (scores.get(o, 70) + scores.get(d, 70)) / 2


def _economic_stability(o: str, d: str) -> float:
    scores = {'India': 72,'Japan': 88,'China': 78,'Germany': 92,'USA': 85,'Singapore': 95,'Thailand': 75,'Vietnam': 68}
    return (scores.get(o, 70) + scores.get(d, 70)) / 2


def _geopolitical_risk(o: str, d: str) -> float:
    scores = {'India': 4.5,'Japan': 2.0,'China': 5.5,'Germany': 2.5,'USA': 3.0,'Singapore': 2.0,'Thailand': 3.5,'Vietnam': 4.0}
    return (scores.get(o, 4.0) + scores.get(d, 4.0)) / 2


def _weather_risk(origin: str, destination: str) -> float:
    risks = {
        'Chennai, India': 6.5,'Mumbai, India': 6.0,'Tokyo, Japan': 5.5,'Shanghai, China': 5.0,
        'Singapore': 3.5,'Hamburg, Germany': 3.0,'Los Angeles, USA': 4.0
    }
    return (risks.get(origin, 4.0) + risks.get(destination, 4.0)) / 2


def _cost_volatility(o: str, d: str) -> float:
    scores = {'India': 5.5,'Japan': 3.0,'China': 4.5,'Germany': 3.5,'USA': 4.0,'Singapore': 3.5,'Thailand': 5.0,'Vietnam': 6.0}
    return (scores.get(o, 4.0) + scores.get(d, 4.0)) / 2


def _trade_frequency(o: str, d: str) -> float:
    mapping = {('India','Japan'): 8.5,('India','China'): 9.0,('China','USA'): 9.5,('Japan','USA'): 8.8,('India','Germany'): 7.5,('China','Germany'): 8.0}
    return mapping.get((o, d)) or mapping.get((d, o)) or 6.0


def _major_ports(origin: str, destination: str):
    port_map = {'Chennai, India': 'Chennai Port','Mumbai, India': 'JNPT/Mumbai Port','Tokyo, Japan': 'Tokyo Port','Shanghai, China': 'Shanghai Port','Singapore': 'Port of Singapore','Hamburg, Germany': 'Port of Hamburg','Los Angeles, USA': 'Port of Los Angeles'}
    return [port_map.get(origin, 'Regional Port'), port_map.get(destination, 'Regional Port')]


def _alternative_routes(origin: str, destination: str):
    return ['Direct Route (Primary)', 'Via Singapore Hub', 'Via Dubai Hub', 'Multi-modal (Air + Sea)']


def _seasonal_factors(origin: str, destination: str):
    return {'monsoon_season': 'June-September (High Risk)','typhoon_season': 'May-October (Medium Risk)','peak_shipping': 'Oct-Jan (High Congestion)','optimal_window': 'February-April (Lower Risk)'}


def _documentation_requirements(o: str, d: str):
    return ['Commercial Invoice','Bill of Lading','Packing List','Certificate of Origin','Insurance Certificate','Country-specific permits']


def _estimate_shipping_cost(distance: int, o: str, d: str):
    base_rate = 2.5
    mult = {'India': 0.8,'Japan': 1.2,'China': 0.9,'Germany': 1.1,'USA': 1.0,'Singapore': 1.3,'Thailand': 0.85,'Vietnam': 0.75}
    om = mult.get(o, 1.0)
    dm = mult.get(d, 1.0)
    base = distance * base_rate * (om + dm) / 2
    return {'min_cost_usd': int(base * 0.8),'max_cost_usd': int(base * 1.3),'currency': 'USD','unit': 'per TEU (20ft container)'}
