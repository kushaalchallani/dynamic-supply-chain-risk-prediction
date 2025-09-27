"""
Flask REST API for Supply Chain Risk Prediction System

This API provides endpoints for risk prediction using the existing ML models.
"""

import sys
import os
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import json
import traceback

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