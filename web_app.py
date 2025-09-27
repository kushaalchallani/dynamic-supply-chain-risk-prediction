"""
Flask REST API for Supply Chain Risk Prediction System

This API provides endpoints for risk prediction using the existing ML models.
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import json
import traceback
import re
import random

# Add the src directory to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))

try:
    from src.supply_chain_risk_prediction.pipelines.prediction_pipeline import CustomDataPredictor
    from src.supply_chain_risk_prediction.logging import logger
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please ensure you're running from the project root directory")
    sys.exit(1)

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)  # Enable CORS for all routes

# Initialize the prediction system
predictor = None

def initialize_predictor():
    """Initialize the ML prediction system"""
    global predictor
    try:
        logger.info("Initializing Supply Chain Risk Predictor API...")
        predictor = CustomDataPredictor()
        logger.info("Predictor initialized successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize predictor: {str(e)}")
        return False

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('risk_analysis.html')

@app.route('/chatbot')
def chatbot():
    """Serve the chatbot interface"""
    return render_template('chatbot.html')

@app.route('/api/test', methods=['GET', 'POST'])
def test_endpoint():
    """Simple test endpoint to verify API is working"""
    return jsonify({
        'success': True,
        'message': 'Test endpoint working',
        'method': request.method,
        'data': request.get_json() if request.method == 'POST' else None
    })

@app.route('/api/chat', methods=['POST'])
def chat_analyze():
    """
    Natural language chat endpoint for supplier and route risk analysis
    Returns JSON matching the frontend's expected structure
    """
    try:
        print("🚀 CHAT ENDPOINT REACHED!")
        
        data = request.get_json()
        print(f"📥 Received data: {data}")
        
        if not data or 'message' not in data:
            return jsonify({
                'success': False,
                'error': 'No message provided'
            }), 400
        
        message = data['message'].strip()
        print(f"💬 Processing message: {message}")

        # 1) Extract supplier or route info
        extracted = extract_supplier_info(message)
        print(f"🔎 Extracted info: {extracted}")

        if not extracted or not extracted.get('success'):
            return jsonify({
                'success': False,
                'error': 'Could not extract supplier/route information from your message.',
                'suggestions': [
                    "Analyze XYZ Corp from China, good quality but delivery issues",
                    "Ship from Chennai to Japan: what are the risks?",
                    "Evaluate a Tier 1 supplier in Germany with stable finances"
                ]
            }), 200

        # Determine analysis type and inputs
        analysis_type = 'route' if extracted.get('analysis_type') == 'route_risk_analysis' else 'supplier'
        supplier_data = extracted.get('data') or {}
        route_metadata = extracted.get('route_metadata') if analysis_type == 'route' else None

        # 2) Validate and predict
        if not predictor:
            return jsonify({'success': False, 'error': 'Prediction system not initialized'}), 500

        validation = predictor.validate_input_data(supplier_data)
        if not validation.get('valid', False):
            return jsonify({
                'success': False,
                'error': 'Data validation failed',
                'validation_errors': validation.get('errors', [])
            }), 200

        prediction_result = predictor.predict_from_dict(supplier_data)
        print(f"🧠 Prediction: {prediction_result}")

        # 3) Build response matching frontend expectations
        def to_supplier_info(data_dict):
            return {
                'name': data_dict.get('supplier_name', 'Unknown Company'),
                'id': data_dict.get('supplier_id', 'SUP_0000'),
                'location': data_dict.get('country', 'Unknown'),
                'tier': str(data_dict.get('supplier_tier', 'Tier_2')).replace('_', ' ')
            }

        def to_risk_assessment(pred, kind):
            score = round(pred.get('risk_score', 0), 2)
            category = pred.get('risk_category', 'Medium')
            if kind == 'route':
                description = get_route_risk_description(score)
                key_factors = get_route_risk_factors(route_metadata or {}, pred)
                confidence = calculate_route_confidence(route_metadata or {'distance_km': 0})
            else:
                description = get_risk_description(score)
                key_factors = pred.get('key_risk_factors', [])
                confidence = calculate_confidence(supplier_data)
            return {
                'score': score,
                'category': category,
                'level_description': description,
                'key_factors': key_factors,
                'confidence': confidence
            }

        def to_action_plan(kind):
            if kind == 'route':
                plan = generate_route_action_plan(route_metadata or {}, prediction_result)
                raw_actions = plan.get('actions', [])
                # Map to frontend schema with owner/estimated_effort
                mapped = []
                for a in raw_actions:
                    mapped.append({
                        'priority': a.get('priority', 'Medium'),
                        'action': a.get('action', 'Action'),
                        'owner': 'Logistics Team' if a.get('priority') == 'High' else 'Operations',
                        'estimated_effort': a.get('timeline', 'During shipment')
                    })
                return mapped
            else:
                return generate_action_plan(supplier_data, prediction_result)

        def to_timeline(kind):
            if kind == 'route':
                t = generate_route_timeline(prediction_result.get('risk_category', 'Medium'), route_metadata or {})
                # Ensure values are strings for frontend rendering
                return {k: (', '.join(v) if isinstance(v, list) else v) for k, v in t.items()}
            else:
                return generate_timeline(prediction_result.get('risk_category', 'Medium'), prediction_result.get('key_risk_factors', []))

        def to_strategic_recommendations(kind):
            if kind == 'route':
                recs = generate_route_recommendations(route_metadata or {}, prediction_result)
                return [f"{r.get('category', 'Recommendation')}: {r.get('recommendation', '')} - {r.get('details', '')} (Impact: {r.get('impact', 'Medium')})" for r in recs]
            else:
                return generate_strategic_recommendations(supplier_data, prediction_result)

        def to_monitoring(kind):
            if kind == 'route':
                return {
                    'frequency': 'Per-shipment monitoring with daily updates',
                    'key_metrics': ['Transit time variance', 'Port congestion', 'Weather alerts', 'Customs clearance time'],
                    'escalation_triggers': ['Delay > 48 hours', 'Port closure', 'Severe weather alerts']
                }
            else:
                return {
                    'frequency': get_monitoring_frequency(prediction_result.get('risk_category', 'Medium')),
                    'key_metrics': get_key_metrics_to_monitor(prediction_result.get('key_risk_factors', [])),
                    'escalation_triggers': get_escalation_triggers(prediction_result.get('risk_category', 'Medium'))
                }

        response_data = {
            'success': True,
            'supplier_info': to_supplier_info(supplier_data),
            'risk_assessment': to_risk_assessment(prediction_result, analysis_type),
            'action_plan': to_action_plan(analysis_type),
            'timeline': to_timeline(analysis_type),
            'strategic_recommendations': to_strategic_recommendations(analysis_type),
            'next_steps': generate_next_steps(prediction_result.get('risk_category', 'Medium')),
            'monitoring': to_monitoring(analysis_type)
        }

        # Optional: include route info but frontend ignores it safely
        if analysis_type == 'route' and route_metadata:
            response_data['route_info'] = {
                'origin': route_metadata.get('origin'),
                'destination': route_metadata.get('destination'),
                'distance_km': route_metadata.get('distance_km'),
                'primary_mode': route_metadata.get('primary_shipping_mode'),
                'major_ports': route_metadata.get('major_ports', [])
            }

        print(f"✅ Sending response: {response_data}")
        return jsonify(response_data)
        
    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        import traceback
        print(f"❌ Traceback: {traceback.format_exc()}")
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500

def extract_route_info(message):
    """
    Extract shipping route information for route-based risk analysis
    Detects patterns like "from Chennai to Japan" or "shipping from X to Y"
    """
    message_lower = message.lower()
    
    # Route detection patterns
    route_patterns = [
        r'(?:from|ship from|shipping from|send from)\s+([a-zA-Z\s]+?)\s+(?:to|into)\s+([a-zA-Z\s]+)',
        r'([a-zA-Z\s]+?)\s+(?:to|->|→)\s+([a-zA-Z\s]+?)(?:\s|$)',
        r'route\s+([a-zA-Z\s]+?)\s+(?:to|->|→)\s+([a-zA-Z\s]+)',
        r'(?:between|from)\s+([a-zA-Z\s]+?)\s+(?:and|to)\s+([a-zA-Z\s]+)',
    ]
    
    origin = None
    destination = None
    
    for pattern in route_patterns:
        match = re.search(pattern, message_lower)
        if match:
            origin = match.group(1).strip()
            destination = match.group(2).strip()
            break
    
    if not origin or not destination:
        return None
    
    # Normalize location names
    origin = normalize_location(origin)
    destination = normalize_location(destination)
    
    if origin and destination:
        return generate_route_risk_data(origin, destination, message)
    
    return None

def normalize_location(location):
    """
    Normalize location names to standard formats
    """
    location = location.strip().title()
    
    # Location mappings
    location_mappings = {
        'Chennai': 'Chennai, India',
        'Mumbai': 'Mumbai, India', 
        'Delhi': 'Delhi, India',
        'Bangalore': 'Bangalore, India',
        'Tokyo': 'Tokyo, Japan',
        'Osaka': 'Osaka, Japan',
        'Shanghai': 'Shanghai, China',
        'Beijing': 'Beijing, China',
        'Hong Kong': 'Hong Kong, China',
        'Singapore': 'Singapore',
        'Bangkok': 'Bangkok, Thailand',
        'Ho Chi Minh': 'Ho Chi Minh City, Vietnam',
        'Manila': 'Manila, Philippines',
        'Seoul': 'Seoul, South Korea',
        'Hamburg': 'Hamburg, Germany',
        'Rotterdam': 'Rotterdam, Netherlands',
        'Long Beach': 'Long Beach, USA',
        'Los Angeles': 'Los Angeles, USA',
        'New York': 'New York, USA',
        'Japan': 'Tokyo, Japan',
        'China': 'Shanghai, China',
        'India': 'Mumbai, India',
        'Germany': 'Hamburg, Germany',
        'USA': 'Los Angeles, USA',
        'Thailand': 'Bangkok, Thailand',
        'Vietnam': 'Ho Chi Minh City, Vietnam'
    }
    
    return location_mappings.get(location, location)

def generate_route_risk_data(origin, destination, message):
    """
    Generate comprehensive route risk analysis data
    """
    route_data = calculate_route_risks(origin, destination)
    
    # Create supplier data format for compatibility with existing ML model
    supplier_data = {
        'supplier_id': generate_route_id(origin, destination),
        'supplier_name': f'Route: {origin} → {destination}',
        'country': get_destination_country(destination),
        'supplier_tier': 'Tier_1',  # Routes are direct
        'financial_health_score': route_data['economic_stability'],
        'delivery_performance': route_data['transit_reliability'],
        'quality_score': route_data['infrastructure_quality'],
        'price_volatility': route_data['cost_volatility'],
        'geopolitical_risk': route_data['geopolitical_risk'],
        'weather_impact_score': route_data['weather_risk'],
        'lead_time_days': route_data['transit_time'],
        'inventory_turnover': route_data['frequency_score']
    }
    
    # Add route-specific metadata
    route_metadata = {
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
    
    return {
        'success': True,
        'data': supplier_data,
        'route_metadata': route_metadata,
        'analysis_type': 'route_risk_analysis'
    }

def calculate_route_risks(origin, destination):
    """
    Calculate comprehensive route-based risk factors
    """
    # Route risk database - in production, this would be in a proper database
    route_risk_db = get_route_risk_database()
    
    route_key = f"{origin}_{destination}"
    
    # Check if we have specific route data
    if route_key in route_risk_db:
        return route_risk_db[route_key]
    
    # Generate estimates based on regions and countries
    origin_country = get_country_from_location(origin)
    dest_country = get_country_from_location(destination)
    
    distance = estimate_distance(origin, destination)
    
    return {
        'distance': distance,
        'transit_time': max(7, distance / 500),  # Rough estimate
        'transit_reliability': get_country_reliability(origin_country, dest_country),
        'infrastructure_quality': get_infrastructure_score(origin_country, dest_country),
        'economic_stability': get_economic_stability(origin_country, dest_country),
        'geopolitical_risk': get_geopolitical_risk(origin_country, dest_country),
        'weather_risk': get_weather_risk(origin, destination),
        'cost_volatility': get_cost_volatility(origin_country, dest_country),
        'frequency_score': get_trade_frequency(origin_country, dest_country),
        'shipping_mode': 'Sea' if distance > 1000 else 'Air/Land',
        'major_ports': get_major_ports(origin, destination),
        'alternative_routes': get_alternative_routes(origin, destination),
        'seasonal_factors': get_seasonal_factors(origin, destination),
        'documentation': get_documentation_requirements(origin_country, dest_country),
        'cost_range': estimate_shipping_cost(distance, origin_country, dest_country)
    }

def generate_route_id(origin, destination):
    """Generate unique route identifier"""
    import hashlib
    route_string = f"{origin}_{destination}_{datetime.now().strftime('%Y%m%d')}"
    return f"ROUTE_{hashlib.md5(route_string.encode()).hexdigest()[:6].upper()}"

def get_destination_country(destination):
    """Extract country from destination"""
    if 'India' in destination:
        return 'India'
    elif 'Japan' in destination:
        return 'Japan'
    elif 'China' in destination:
        return 'China'
    elif 'Germany' in destination:
        return 'Germany'
    elif 'USA' in destination:
        return 'USA'
    elif 'Singapore' in destination:
        return 'Singapore'
    elif 'Thailand' in destination:
        return 'Thailand'
    elif 'Vietnam' in destination:
        return 'Vietnam'
    else:
        return 'Unknown'

def get_country_from_location(location):
    """Extract country from location string"""
    if 'India' in location:
        return 'India'
    elif 'Japan' in location:
        return 'Japan'
    elif 'China' in location:
        return 'China'
    elif 'Germany' in location:
        return 'Germany'
    elif 'USA' in location:
        return 'USA'
    elif 'Singapore' in location:
        return 'Singapore'
    elif 'Thailand' in location:
        return 'Thailand'
    elif 'Vietnam' in location:
        return 'Vietnam'
    else:
        return location.split(',')[-1].strip() if ',' in location else 'Unknown'

def estimate_distance(origin, destination):
    """Estimate distance between locations (in km)"""
    # Simplified distance estimates - in production, use geolocation APIs
    distance_matrix = {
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
    
    return distance_matrix.get(key1) or distance_matrix.get(key2) or 5000

def get_country_reliability(origin_country, dest_country):
    """Get transit reliability score between countries"""
    reliability_scores = {
        'India': 70, 'Japan': 95, 'China': 75, 'Germany': 92,
        'USA': 88, 'Singapore': 90, 'Thailand': 78, 'Vietnam': 65
    }
    
    origin_score = reliability_scores.get(origin_country, 70)
    dest_score = reliability_scores.get(dest_country, 70)
    return (origin_score + dest_score) / 2

def get_infrastructure_score(origin_country, dest_country):
    """Get infrastructure quality score"""
    infra_scores = {
        'India': 65, 'Japan': 95, 'China': 82, 'Germany': 93,
        'USA': 85, 'Singapore': 98, 'Thailand': 72, 'Vietnam': 58
    }
    
    origin_score = infra_scores.get(origin_country, 70)
    dest_score = infra_scores.get(dest_country, 70)
    return (origin_score + dest_score) / 2

def get_economic_stability(origin_country, dest_country):
    """Get economic stability score"""
    stability_scores = {
        'India': 72, 'Japan': 88, 'China': 78, 'Germany': 92,
        'USA': 85, 'Singapore': 95, 'Thailand': 75, 'Vietnam': 68
    }
    
    origin_score = stability_scores.get(origin_country, 70)
    dest_score = stability_scores.get(dest_country, 70)
    return (origin_score + dest_score) / 2

def get_geopolitical_risk(origin_country, dest_country):
    """Get geopolitical risk score (higher = more risk)"""
    risk_scores = {
        'India': 4.5, 'Japan': 2.0, 'China': 5.5, 'Germany': 2.5,
        'USA': 3.0, 'Singapore': 2.0, 'Thailand': 3.5, 'Vietnam': 4.0
    }
    
    origin_risk = risk_scores.get(origin_country, 4.0)
    dest_risk = risk_scores.get(dest_country, 4.0)
    return (origin_risk + dest_risk) / 2

def get_weather_risk(origin, destination):
    """Get weather-related risk score"""
    weather_risks = {
        'Chennai, India': 6.5,  # Monsoons, cyclones
        'Mumbai, India': 6.0,   # Monsoons
        'Tokyo, Japan': 5.5,    # Typhoons, earthquakes
        'Shanghai, China': 5.0,  # Typhoons
        'Singapore': 3.5,       # Generally stable
        'Hamburg, Germany': 3.0, # Mild weather
        'Los Angeles, USA': 4.0  # Earthquakes, wildfires
    }
    
    origin_risk = weather_risks.get(origin, 4.0)
    dest_risk = weather_risks.get(destination, 4.0)
    return (origin_risk + dest_risk) / 2

def get_cost_volatility(origin_country, dest_country):
    """Get cost volatility score"""
    volatility_scores = {
        'India': 5.5, 'Japan': 3.0, 'China': 4.5, 'Germany': 3.5,
        'USA': 4.0, 'Singapore': 3.5, 'Thailand': 5.0, 'Vietnam': 6.0
    }
    
    origin_vol = volatility_scores.get(origin_country, 4.0)
    dest_vol = volatility_scores.get(dest_country, 4.0)
    return (origin_vol + dest_vol) / 2

def get_trade_frequency(origin_country, dest_country):
    """Get trade frequency score (higher = more frequent)"""
    frequency_scores = {
        ('India', 'Japan'): 8.5,
        ('India', 'China'): 9.0,
        ('China', 'USA'): 9.5,
        ('Japan', 'USA'): 8.8,
        ('India', 'Germany'): 7.5,
        ('China', 'Germany'): 8.0
    }
    
    key1 = (origin_country, dest_country)
    key2 = (dest_country, origin_country)
    
    return frequency_scores.get(key1) or frequency_scores.get(key2) or 6.0

def get_major_ports(origin, destination):
    """Get major ports along the route"""
    port_mappings = {
        'Chennai, India': 'Chennai Port',
        'Mumbai, India': 'JNPT/Mumbai Port',
        'Tokyo, Japan': 'Tokyo Port',
        'Shanghai, China': 'Shanghai Port',
        'Singapore': 'Port of Singapore',
        'Hamburg, Germany': 'Port of Hamburg',
        'Los Angeles, USA': 'Port of Los Angeles'
    }
    
    origin_port = port_mappings.get(origin, 'Regional Port')
    dest_port = port_mappings.get(destination, 'Regional Port')
    
    return [origin_port, dest_port]

def get_alternative_routes(origin, destination):
    """Get alternative shipping routes"""
    return [
        'Direct Route (Primary)',
        'Via Singapore Hub',
        'Via Dubai Hub',
        'Multi-modal (Air + Sea)'
    ]

def get_seasonal_factors(origin, destination):
    """Get seasonal risk factors"""
    return {
        'monsoon_season': 'June-September (High Risk)',
        'typhoon_season': 'May-October (Medium Risk)',
        'peak_shipping': 'Oct-Jan (High Congestion)',
        'optimal_window': 'February-April (Lower Risk)'
    }

def get_documentation_requirements(origin_country, dest_country):
    """Get required shipping documentation"""
    return [
        'Commercial Invoice',
        'Bill of Lading',
        'Packing List',
        'Certificate of Origin',
        'Insurance Certificate',
        'Country-specific permits'
    ]

def estimate_shipping_cost(distance, origin_country, dest_country):
    """Estimate shipping cost range"""
    base_rate = 2.5  # USD per km per TEU
    country_multipliers = {
        'India': 0.8, 'Japan': 1.2, 'China': 0.9, 'Germany': 1.1,
        'USA': 1.0, 'Singapore': 1.3, 'Thailand': 0.85, 'Vietnam': 0.75
    }
    
    origin_mult = country_multipliers.get(origin_country, 1.0)
    dest_mult = country_multipliers.get(dest_country, 1.0)
    
    base_cost = distance * base_rate * (origin_mult + dest_mult) / 2
    
    return {
        'min_cost_usd': int(base_cost * 0.8),
        'max_cost_usd': int(base_cost * 1.3),
        'currency': 'USD',
        'unit': 'per TEU (20ft container)'
    }

def get_route_risk_database():
    """Comprehensive route risk database"""
    return {
        'Chennai, India_Tokyo, Japan': {
            'distance': 5950,
            'transit_time': 14,  # days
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
        },
        'Mumbai, India_Shanghai, China': {
            'distance': 4200,
            'transit_time': 10,
            'transit_reliability': 75,
            'infrastructure_quality': 73,
            'economic_stability': 75,
            'geopolitical_risk': 5.0,
            'weather_risk': 5.5,
            'cost_volatility': 5.0,
            'frequency_score': 9.0,
            'shipping_mode': 'Sea',
            'major_ports': ['JNPT Mumbai', 'Shanghai Port'],
            'alternative_routes': ['Direct Route', 'Via Singapore', 'Via Hong Kong'],
            'seasonal_factors': {
                'monsoon_risk': 'June-September (High)',
                'optimal_season': 'October-May'
            },
            'documentation': ['Commercial Invoice', 'Bill of Lading', 'Certificate of Origin'],
            'cost_range': {'min_cost_usd': 2800, 'max_cost_usd': 4100, 'currency': 'USD', 'unit': 'per TEU'}
        }
    }

def extract_supplier_info(message):
    """
    Extract supplier/route information from natural language description
    Handles both supplier analysis and route-based shipping analysis
    """
    try:
        # Check if this is a route-based query
        route_info = extract_route_info(message)
        if route_info:
            return route_info
        
        # Standard supplier analysis
        # Initialize with defaults
        supplier_data = {
            'supplier_id': generate_supplier_id(),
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
        
        message_lower = message.lower()
        
        # Extract company name (first capitalized word or after "analyze"/"evaluate"/"check")
        name_patterns = [
            r'(?:analyze|evaluate|check|assess)\s+([A-Z][a-zA-Z0-9\s&\.-]+?)(?:\s+from|\s+in|\s+,)',
            r'^([A-Z][a-zA-Z0-9\s&\.-]+?)(?:\s+from|\s+in|\s+,)',
            r'company\s+([A-Z][a-zA-Z0-9\s&\.-]+)',
            r'supplier\s+([A-Z][a-zA-Z0-9\s&\.-]+)'
        ]
        
        for pattern in name_patterns:
            match = re.search(pattern, message)
            if match:
                supplier_data['supplier_name'] = match.group(1).strip()
                break
        
        # Extract country
        countries = {
            'china': 'China', 'germany': 'Germany', 'india': 'India', 'usa': 'USA', 'japan': 'Japan',
            'south korea': 'South Korea', 'korea': 'South Korea', 'mexico': 'Mexico', 'brazil': 'Brazil',
            'vietnam': 'Vietnam', 'thailand': 'Thailand', 'malaysia': 'Malaysia', 'singapore': 'Singapore'
        }
        
        for country_key, country_value in countries.items():
            if country_key in message_lower:
                supplier_data['country'] = country_value
                break
        
        # Extract supplier tier
        if 'tier 1' in message_lower or 'tier-1' in message_lower or 'primary' in message_lower:
            supplier_data['supplier_tier'] = 'Tier_1'
        elif 'tier 3' in message_lower or 'tier-3' in message_lower or 'sub' in message_lower:
            supplier_data['supplier_tier'] = 'Tier_3'
        else:
            supplier_data['supplier_tier'] = 'Tier_2'
        
        # Extract performance indicators
        performance_indicators = {
            # Financial Health
            'excellent financials': 95, 'strong finances': 90, 'good finances': 80, 'stable finances': 75,
            'financial issues': 40, 'financial problems': 30, 'bankruptcy': 15, 'poor finances': 25,
            'financially stable': 80, 'financially strong': 85, 'cash flow issues': 35,
            
            # Quality
            'excellent quality': 95, 'high quality': 90, 'good quality': 85, 'decent quality': 75,
            'quality issues': 50, 'poor quality': 30, 'quality problems': 40, 'defective': 25,
            'premium quality': 95, 'top quality': 90,
            
            # Delivery
            'excellent delivery': 95, 'reliable delivery': 90, 'good delivery': 85, 'on time': 85,
            'delivery issues': 50, 'late deliveries': 40, 'delivery problems': 45, 'unreliable': 35,
            'always late': 25, 'never on time': 30, 'prompt delivery': 90,
            
            # General performance
            'excellent performance': 90, 'good performance': 80, 'poor performance': 40,
            'reliable': 85, 'unreliable': 35, 'consistent': 80, 'inconsistent': 45
        }
        
        # Apply performance indicators
        for indicator, base_score in performance_indicators.items():
            if indicator in message_lower:
                if 'financial' in indicator:
                    supplier_data['financial_health_score'] = base_score
                elif 'quality' in indicator:
                    supplier_data['quality_score'] = base_score
                elif 'delivery' in indicator or 'time' in indicator:
                    supplier_data['delivery_performance'] = base_score
        
        # Extract risk factors
        risk_factors = {
            'geopolitical': ['political', 'unstable region', 'sanctions', 'trade war', 'political risk'],
            'weather': ['weather', 'climate', 'hurricane', 'flood', 'drought', 'natural disaster'],
            'price': ['expensive', 'cheap', 'price volatility', 'cost fluctuation', 'pricing issues']
        }
        
        for risk_type, keywords in risk_factors.items():
            for keyword in keywords:
                if keyword in message_lower:
                    if risk_type == 'geopolitical':
                        supplier_data['geopolitical_risk'] = 8.0 if 'high' in message_lower else 6.5
                    elif risk_type == 'weather':
                        supplier_data['weather_impact_score'] = 7.0
                    elif risk_type == 'price':
                        supplier_data['price_volatility'] = 6.0
        
        # Adjust scores based on sentiment
        negative_words = ['bad', 'poor', 'terrible', 'awful', 'horrible', 'issues', 'problems', 'concerns']
        positive_words = ['excellent', 'great', 'amazing', 'outstanding', 'perfect', 'reliable', 'consistent']
        
        negative_count = sum(1 for word in negative_words if word in message_lower)
        positive_count = sum(1 for word in positive_words if word in message_lower)
        
        # Apply sentiment adjustment
        if negative_count > positive_count:
            adjustment = -10 * (negative_count - positive_count)
            supplier_data['financial_health_score'] = max(10, supplier_data['financial_health_score'] + adjustment)
            supplier_data['delivery_performance'] = max(10, supplier_data['delivery_performance'] + adjustment)
            supplier_data['quality_score'] = max(10, supplier_data['quality_score'] + adjustment)
        elif positive_count > negative_count:
            adjustment = 10 * (positive_count - negative_count)
            supplier_data['financial_health_score'] = min(100, supplier_data['financial_health_score'] + adjustment)
            supplier_data['delivery_performance'] = min(100, supplier_data['delivery_performance'] + adjustment)
            supplier_data['quality_score'] = min(100, supplier_data['quality_score'] + adjustment)
        
        # Adjust other metrics based on country risk
        high_risk_countries = ['China', 'India']
        if supplier_data['country'] in high_risk_countries:
            supplier_data['geopolitical_risk'] += 2.0
            supplier_data['weather_impact_score'] += 1.0
        
        return {
            'success': True,
            'data': supplier_data,
            'extracted_info': {
                'company': supplier_data['supplier_name'],
                'location': supplier_data['country'],
                'tier': supplier_data['supplier_tier'],
                'sentiment': 'positive' if positive_count > negative_count else 'negative' if negative_count > positive_count else 'neutral'
            }
        }
        
    except Exception as e:
        logger.error(f"Error extracting supplier info: {str(e)}")
        return {
            'success': False,
            'error': f'Failed to extract supplier information: {str(e)}'
        }

def generate_supplier_id():
    """Generate a unique supplier ID"""
    return f"SUP_{random.randint(1000, 9999)}"

def generate_enhanced_response(supplier_data, prediction_result, original_message, route_metadata=None, analysis_type='supplier_analysis'):
    """
    Generate enhanced response with action plan, timeline, and detailed recommendations
    Handles both supplier analysis and route analysis
    """
    risk_score = prediction_result['risk_score']
    risk_category = prediction_result['risk_category']
    
    # Route-specific analysis
    if analysis_type == 'route_risk_analysis' and route_metadata:
        return generate_route_enhanced_response(supplier_data, prediction_result, route_metadata)

def generate_route_enhanced_response(supplier_data, prediction_result, route_metadata):
    """
    Generate enhanced response specifically for route risk analysis
    """
    risk_score = prediction_result['risk_score']
    risk_category = prediction_result['risk_category']
    
    # Route-specific action plan
    action_plan = generate_route_action_plan(route_metadata, prediction_result)
    
    # Route-specific timeline
    timeline = generate_route_timeline(risk_category, route_metadata)
    
    # Route-specific recommendations
    strategic_recommendations = generate_route_recommendations(route_metadata, prediction_result)
    
    return {
        'success': True,
        'message_type': 'route_risk_analysis',
        'route_info': {
            'origin': route_metadata['origin'],
            'destination': route_metadata['destination'],
            'distance': f"{route_metadata['distance_km']:,} km",
            'estimated_transit_time': f"{int(supplier_data['lead_time_days'])} days",
            'primary_mode': route_metadata['primary_shipping_mode'],
            'major_ports': route_metadata['major_ports']
        },
        'risk_assessment': {
            'score': round(risk_score, 2),
            'category': risk_category,
            'level_description': get_route_risk_description(risk_score),
            'key_risk_factors': get_route_risk_factors(route_metadata, prediction_result),
            'confidence': calculate_route_confidence(route_metadata)
        },
        'shipping_analysis': {
            'cost_estimate': route_metadata['estimated_cost_range'],
            'seasonal_considerations': route_metadata['seasonal_factors'],
            'documentation_required': route_metadata['documentation_requirements'],
            'alternative_routes': route_metadata['alternative_routes']
        },
        'action_plan': action_plan,
        'timeline': timeline,
        'strategic_recommendations': strategic_recommendations,
        'route_specific_insights': {
            'optimal_shipping_window': get_optimal_shipping_window(route_metadata),
            'risk_mitigation_strategies': get_route_risk_mitigation(route_metadata),
            'monitoring_checkpoints': get_route_monitoring_points(route_metadata)
        }
    }

def generate_route_action_plan(route_metadata, prediction_result):
    """Generate route-specific action plan"""
    risk_score = prediction_result['risk_score']
    actions = []
    
    if risk_score > 70:
        actions.extend([
            {
                'priority': 'High',
                'action': 'Secure comprehensive cargo insurance',
                'description': 'Given high route risk, ensure full coverage including delays and weather disruptions',
                'timeline': 'Before shipment'
            },
            {
                'priority': 'High', 
                'action': 'Consider alternative routes',
                'description': f"Evaluate safer alternatives like {', '.join(route_metadata['alternative_routes'][:2])}",
                'timeline': 'Within 1-2 days'
            },
            {
                'priority': 'High',
                'action': 'Implement real-time tracking',
                'description': 'Set up GPS tracking and regular status updates throughout journey',
                'timeline': 'During shipment'
            }
        ])
    elif risk_score > 40:
        actions.extend([
            {
                'priority': 'Medium',
                'action': 'Review seasonal timing',
                'description': 'Consider optimal shipping windows to avoid weather risks',
                'timeline': 'Planning phase'
            },
            {
                'priority': 'Medium',
                'action': 'Verify documentation',
                'description': 'Ensure all required documents are prepared and verified',
                'timeline': '1 week before shipment'
            }
        ])
    else:
        actions.extend([
            {
                'priority': 'Low',
                'action': 'Standard monitoring',
                'description': 'Regular tracking and communication with shipping partners',
                'timeline': 'During shipment'
            }
        ])
    
    return {
        'total_actions': len(actions),
        'high_priority': len([a for a in actions if a['priority'] == 'High']),
        'actions': actions
    }

def generate_route_timeline(risk_category, route_metadata):
    """Generate route-specific timeline"""
    base_transit = int(route_metadata.get('distance_km', 5000) / 400)  # Rough estimate
    
    if risk_category == 'High':
        return {
            'immediate': ['Secure insurance', 'Review route alternatives', 'Contact freight forwarder'],
            'within_48_hours': ['Finalize shipping arrangements', 'Prepare emergency contacts'],
            'week_1': ['Complete documentation', 'Set up tracking systems'],
            'during_transit': ['Monitor weather conditions', 'Daily status updates'],
            'estimated_total_time': f"{base_transit + 3}-{base_transit + 7} days"
        }
    elif risk_category == 'Medium':
        return {
            'immediate': ['Verify documentation requirements'],
            'within_week': ['Book shipping slot', 'Arrange insurance'],
            'during_transit': ['Regular tracking updates'],
            'estimated_total_time': f"{base_transit}-{base_transit + 2} days"
        }
    else:
        return {
            'immediate': ['Book standard shipping'],
            'during_transit': ['Standard tracking'],
            'estimated_total_time': f"{base_transit} days"
        }

def generate_route_recommendations(route_metadata, prediction_result):
    """Generate route-specific strategic recommendations"""
    recommendations = []
    
    # Seasonal recommendations
    recommendations.append({
        'category': 'Timing Optimization',
        'recommendation': 'Schedule shipments during optimal weather windows',
        'details': f"Best seasons: {route_metadata['seasonal_factors'].get('optimal_window', 'October-March')}",
        'impact': 'High'
    })
    
    # Cost optimization
    cost_info = route_metadata['estimated_cost_range']
    recommendations.append({
        'category': 'Cost Management', 
        'recommendation': 'Leverage volume discounts and consolidation',
        'details': f"Current estimate: ${cost_info['min_cost_usd']:,}-${cost_info['max_cost_usd']:,} {cost_info['unit']}",
        'impact': 'Medium'
    })
    
    # Route diversification
    recommendations.append({
        'category': 'Risk Diversification',
        'recommendation': 'Develop multi-route strategy',
        'details': f"Primary alternatives: {', '.join(route_metadata['alternative_routes'][:3])}",
        'impact': 'High'
    })
    
    return recommendations

def get_route_risk_description(risk_score):
    """Get route-specific risk description"""
    if risk_score >= 70:
        return "High-risk shipping route with significant challenges including weather, geopolitical, or infrastructure concerns"
    elif risk_score >= 40:
        return "Moderate-risk route with some seasonal or logistical considerations requiring attention"
    else:
        return "Low-risk route with generally stable shipping conditions and reliable infrastructure"

def get_route_risk_factors(route_metadata, prediction_result):
    """Extract route-specific risk factors"""
    factors = []
    
    if prediction_result['risk_score'] > 60:
        factors.extend(['Distance/Transit Time', 'Weather Exposure', 'Geopolitical Factors'])
    
    if route_metadata.get('distance_km', 0) > 8000:
        factors.append('Long-Distance Route')
    
    # Add seasonal factors
    current_season = datetime.now().month
    if current_season in [6, 7, 8, 9]:  # Monsoon/Typhoon season
        factors.append('Seasonal Weather Risk')
    
    return factors

def calculate_route_confidence(route_metadata):
    """Calculate confidence in route analysis"""
    # Higher confidence for well-established routes
    if route_metadata['distance_km'] in [5950, 4200]:  # Known routes in our database
        return 92
    else:
        return 78  # Estimated routes

def get_optimal_shipping_window(route_metadata):
    """Get optimal shipping timing"""
    return route_metadata['seasonal_factors'].get('optimal_season', 'October-April (avoiding monsoon season)')

def get_route_risk_mitigation(route_metadata):
    """Get route-specific risk mitigation strategies"""
    return [
        'Comprehensive cargo insurance with weather coverage',
        'Real-time GPS tracking and communication systems',
        'Flexible routing options with pre-approved alternatives',
        'Regular weather monitoring and route adjustments',
        'Backup transportation arrangements'
    ]

def get_route_monitoring_points(route_metadata):
    """Get key monitoring checkpoints along route"""
    return [
        f"Origin: {route_metadata['origin']} - Departure confirmation",
        f"Major Hub: Singapore/Dubai - Transit status update",
        f"Destination: {route_metadata['destination']} - Arrival notification",
        "Customs Clearance - Documentation processing",
        "Final Delivery - Completion confirmation"
    ]
    
    # Standard supplier analysis
    action_plan = generate_action_plan(supplier_data, prediction_result)
    timeline = generate_timeline(risk_category, prediction_result.get('key_risk_factors', []))
    strategic_recommendations = generate_strategic_recommendations(supplier_data, prediction_result)
    
    return {
        'success': True,
        'message_type': 'risk_analysis',
        'supplier_info': {
            'name': supplier_data['supplier_name'],
            'id': supplier_data['supplier_id'],
            'location': supplier_data['country'],
            'tier': supplier_data['supplier_tier'].replace('_', ' ')
        },
        'risk_assessment': {
            'score': round(risk_score, 2),
            'category': risk_category,
            'level_description': get_risk_description(risk_score),
            'key_factors': prediction_result.get('key_risk_factors', []),
            'confidence': calculate_confidence(supplier_data)
        },
        'action_plan': action_plan,
        'timeline': timeline,
        'strategic_recommendations': strategic_recommendations,
        'next_steps': generate_next_steps(risk_category),
        'monitoring': {
            'frequency': get_monitoring_frequency(risk_category),
            'key_metrics': get_key_metrics_to_monitor(prediction_result.get('key_risk_factors', [])),
            'escalation_triggers': get_escalation_triggers(risk_category)
        },
        'extracted_from_message': original_message[:100] + '...' if len(original_message) > 100 else original_message,
        'analysis_timestamp': prediction_result.get('timestamp')
    }

def generate_action_plan(supplier_data, prediction_result):
    """Generate specific action plan based on risk factors"""
    actions = []
    risk_score = prediction_result['risk_score']
    key_factors = prediction_result.get('key_risk_factors', [])
    
    if risk_score >= 70:  # High Risk
        actions.extend([
            {
                'priority': 'Critical',
                'action': 'Immediate supplier audit and on-site assessment',
                'owner': 'Supply Chain Manager',
                'estimated_effort': '2-3 weeks'
            },
            {
                'priority': 'Critical',
                'action': 'Activate backup suppliers and increase safety stock',
                'owner': 'Procurement Team',
                'estimated_effort': '1 week'
            }
        ])
    elif risk_score >= 40:  # Medium Risk
        actions.extend([
            {
                'priority': 'High',
                'action': 'Schedule supplier performance review meeting',
                'owner': 'Category Manager',
                'estimated_effort': '1 week'
            },
            {
                'priority': 'Medium',
                'action': 'Develop supplier improvement plan',
                'owner': 'Supplier Development Team',
                'estimated_effort': '2-4 weeks'
            }
        ])
    else:  # Low Risk
        actions.extend([
            {
                'priority': 'Low',
                'action': 'Continue regular monitoring and quarterly reviews',
                'owner': 'Procurement Team',
                'estimated_effort': 'Ongoing'
            }
        ])
    
    # Add specific actions based on risk factors
    for factor in key_factors:
        if 'financial' in factor.lower():
            actions.append({
                'priority': 'High',
                'action': 'Request updated financial statements and credit reports',
                'owner': 'Finance Team',
                'estimated_effort': '1-2 weeks'
            })
        elif 'delivery' in factor.lower() or 'performance' in factor.lower():
            actions.append({
                'priority': 'Medium',
                'action': 'Implement delivery performance tracking dashboard',
                'owner': 'Supply Chain Team',
                'estimated_effort': '2-3 weeks'
            })
        elif 'geopolitical' in factor.lower():
            actions.append({
                'priority': 'Medium',
                'action': 'Assess alternative suppliers in different regions',
                'owner': 'Strategic Sourcing',
                'estimated_effort': '4-6 weeks'
            })
    
    return actions

def generate_timeline(risk_category, key_factors):
    """Generate implementation timeline based on risk level"""
    if risk_category == 'High':
        return {
            'immediate': '24-48 hours: Alert stakeholders, activate contingency plans',
            'short_term': '1-2 weeks: Implement emergency measures, conduct supplier audit',
            'medium_term': '1-3 months: Execute improvement plan, monitor progress',
            'long_term': '3-6 months: Evaluate supplier relationship, make strategic decisions'
        }
    elif risk_category == 'Medium':
        return {
            'immediate': '1 week: Schedule review meetings, gather additional data',
            'short_term': '2-4 weeks: Develop improvement plan, set expectations',
            'medium_term': '2-4 months: Implement improvements, track progress',
            'long_term': '6-12 months: Reassess supplier performance and relationship'
        }
    else:  # Low Risk
        return {
            'immediate': 'No immediate action required',
            'short_term': '1 month: Continue regular monitoring',
            'medium_term': '3-6 months: Quarterly performance review',
            'long_term': '12 months: Annual strategic review'
        }

def generate_strategic_recommendations(supplier_data, prediction_result):
    """Generate strategic recommendations based on analysis"""
    recommendations = []
    risk_score = prediction_result['risk_score']
    
    if risk_score >= 70:
        recommendations.extend([
            '🚨 Consider diversifying supplier base to reduce dependency',
            '🔍 Implement enhanced due diligence processes',
            '📋 Develop detailed contingency plans for supply disruption',
            '🤝 Engage with supplier leadership on improvement initiatives'
        ])
    elif risk_score >= 40:
        recommendations.extend([
            '📈 Implement supplier development program',
            '📊 Increase monitoring frequency and KPI tracking',
            '🎯 Set clear performance improvement targets',
            '🔄 Regular supplier business reviews'
        ])
    else:
        recommendations.extend([
            '✅ Maintain current relationship and monitoring practices',
            '🏆 Consider this supplier for additional business opportunities',
            '📚 Use as benchmark for other supplier evaluations',
            '🤝 Explore strategic partnership opportunities'
        ])
    
    return recommendations

def generate_next_steps(risk_category):
    """Generate immediate next steps"""
    if risk_category == 'High':
        return [
            'Schedule emergency supplier review meeting within 48 hours',
            'Contact backup suppliers to confirm capacity',
            'Review and update contingency plans',
            'Notify key stakeholders of potential supply risk'
        ]
    elif risk_category == 'Medium':
        return [
            'Schedule supplier performance review within 1 week',
            'Collect additional supplier data and documentation',
            'Assess current contract terms and conditions',
            'Develop supplier improvement roadmap'
        ]
    else:
        return [
            'Continue regular monitoring and reporting',
            'Maintain current relationship management practices',
            'Consider opportunities for deeper collaboration',
            'Document best practices for other suppliers'
        ]

def get_risk_description(risk_score):
    """Get detailed risk level description"""
    if risk_score >= 70:
        return "High risk requiring immediate attention and action"
    elif risk_score >= 40:
        return "Medium risk requiring monitoring and improvement measures"
    else:
        return "Low risk with stable supplier relationship"

def calculate_confidence(supplier_data):
    """Calculate confidence level of the assessment"""
    # Simple confidence calculation based on data completeness
    return "High" if supplier_data['supplier_name'] != 'Unknown Company' else "Medium"

def get_monitoring_frequency(risk_category):
    """Get recommended monitoring frequency"""
    frequencies = {
        'High': 'Weekly monitoring with daily alerts',
        'Medium': 'Bi-weekly monitoring with weekly reports',
        'Low': 'Monthly monitoring with quarterly reviews'
    }
    return frequencies.get(risk_category, 'Monthly')

def get_key_metrics_to_monitor(key_factors):
    """Get key metrics to monitor based on risk factors"""
    base_metrics = ['Delivery performance', 'Quality scores', 'Financial health indicators']
    
    if any('geopolitical' in factor.lower() for factor in key_factors):
        base_metrics.append('Geopolitical stability indices')
    if any('weather' in factor.lower() for factor in key_factors):
        base_metrics.append('Weather and climate impact assessments')
    if any('financial' in factor.lower() for factor in key_factors):
        base_metrics.append('Credit ratings and financial statements')
    
    return base_metrics

def get_escalation_triggers(risk_category):
    """Get escalation triggers based on risk category"""
    if risk_category == 'High':
        return [
            'Any delivery delay > 24 hours',
            'Quality issues affecting production',
            'Financial distress indicators'
        ]
    elif risk_category == 'Medium':
        return [
            'Delivery delays > 3 days',
            'Quality score drop > 10 points',
            'Payment delays or financial concerns'
        ]
    else:
        return [
            'Delivery delays > 1 week',
            'Significant quality degradation',
            'Major financial events'
        ]

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'predictor_ready': predictor is not None,
        'message': 'Supply Chain Risk Prediction API is running'
    })

@app.route('/api/predict', methods=['POST'])
def predict_risk():
    """
    Main prediction endpoint
    
    Expected JSON payload:
    {
        "supplier_id": "SUP_001",
        "supplier_name": "Test Company",
        "country": "China",
        "supplier_tier": "Tier_1",
        "financial_health_score": 65.0,
        "delivery_performance": 78.0,
        "quality_score": 82.0,
        "price_volatility": 4.2,
        "geopolitical_risk": 7.5,
        "weather_impact_score": 6.1,
        "lead_time_days": 45.0,
        "inventory_turnover": 5.2
    }
    """
    try:
        if not predictor:
            return jsonify({
                'success': False,
                'error': 'Prediction system not initialized'
            }), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No JSON data provided'
            }), 400
        
        logger.info(f"Received prediction request for supplier: {data.get('supplier_name', 'Unknown')}")
        
        # Validate input data
        validation = predictor.validate_input_data(data)
        if not validation['valid']:
            logger.warning(f"Data validation failed: {validation['errors']}")
            return jsonify({
                'success': False,
                'error': 'Data validation failed',
                'validation_errors': validation['errors']
            }), 400
        
        # Make prediction
        result = predictor.predict_from_dict(data)
        
        # Format response to match terminal output
        response = {
            'success': True,
            'supplier_id': data.get('supplier_id'),
            'supplier_name': data.get('supplier_name'),
            'risk_score': round(result['risk_score'], 2),
            'risk_category': result['risk_category'],
            'key_risk_factors': result.get('key_risk_factors', []),
            'recommendations': result.get('recommendations', []),
            'prediction_timestamp': result.get('timestamp'),
            'model_info': {
                'algorithm': 'LinearRegression',
                'accuracy': '79.27% R²'
            }
        }
        
        logger.info(f"Prediction completed - Risk Score: {response['risk_score']}, Category: {response['risk_category']}")
        
        return jsonify(response)
        
    except Exception as e:
        error_msg = f"Prediction error: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        
        return jsonify({
            'success': False,
            'error': error_msg,
            'details': str(e)
        }), 500

@app.route('/api/validate', methods=['POST'])
def validate_input():
    """Validate supplier data without making a prediction"""
    try:
        if not predictor:
            return jsonify({
                'success': False,
                'error': 'Validation system not initialized'
            }), 500
        
        data = request.get_json()
        if not data:
            return jsonify({
                'success': False,
                'error': 'No JSON data provided'
            }), 400
        
        validation = predictor.validate_input_data(data)
        
        return jsonify({
            'success': True,
            'valid': validation['valid'],
            'errors': validation.get('errors', []),
            'warnings': validation.get('warnings', [])
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Validation error: {str(e)}'
        }), 500

@app.route('/api/sample-data', methods=['GET'])
def get_sample_data():
    """Get sample supplier data for testing"""
    sample_data = [
        {
            'supplier_id': 'SUP_001',
            'supplier_name': 'Global Manufacturing Co',
            'country': 'China',
            'supplier_tier': 'Tier_1',
            'financial_health_score': 65.0,
            'delivery_performance': 78.0,
            'quality_score': 82.0,
            'price_volatility': 4.2,
            'geopolitical_risk': 7.5,
            'weather_impact_score': 6.1,
            'lead_time_days': 45.0,
            'inventory_turnover': 5.2
        },
        {
            'supplier_id': 'SUP_002', 
            'supplier_name': 'Precision Parts Ltd',
            'country': 'Germany',
            'supplier_tier': 'Tier_2',
            'financial_health_score': 88.0,
            'delivery_performance': 92.0,
            'quality_score': 89.0,
            'price_volatility': 1.8,
            'geopolitical_risk': 2.1,
            'weather_impact_score': 2.5,
            'lead_time_days': 18.0,
            'inventory_turnover': 11.3
        },
        {
            'supplier_id': 'SUP_003',
            'supplier_name': 'Emerging Tech Supplies',
            'country': 'India',
            'supplier_tier': 'Tier_3',
            'financial_health_score': 45.0,
            'delivery_performance': 62.0,
            'quality_score': 71.0,
            'price_volatility': 6.8,
            'geopolitical_risk': 8.2,
            'weather_impact_score': 7.8,
            'lead_time_days': 52.0,
            'inventory_turnover': 3.1
        }
    ]
    
    return jsonify({
        'success': True,
        'samples': sample_data
    })

if __name__ == '__main__':
    # Initialize the prediction system
    if initialize_predictor():
        logger.info("Starting Supply Chain Risk Prediction API server...")
        logger.info("API will be available at http://localhost:5000")
        logger.info("Health check: http://localhost:5000/api/health")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        logger.error("Failed to initialize prediction system. Exiting.")
        sys.exit(1)