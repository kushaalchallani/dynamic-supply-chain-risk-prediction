#!/usr/bin/env python3
"""
Flask Web Application for Supply Chain Risk Prediction System
Provides a user-friendly web interface for the ML model
"""

import os
import sys
import json
import pandas as pd
from pathlib import Path
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
import joblib
import numpy as np
from datetime import datetime

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root / 'src'))

from src.supply_chain_risk_prediction.logging import logger
from src.supply_chain_risk_prediction.config.configuration import ConfigurationManager
from src.supply_chain_risk_prediction.pipelines.training_pipeline import TrainingPipeline

app = Flask(__name__)
app.secret_key = 'supply_chain_risk_prediction_secret_key'

# Global variables for loaded models
model = None
preprocessor = None
country_encoder = None
supplier_tier_encoder = None

def load_trained_model():
    """Load the trained model and preprocessors"""
    global model, preprocessor, country_encoder, supplier_tier_encoder
    
    try:
        model_path = project_root / "artifacts" / "model_trainer" / "trained_model.pkl"
        preprocessor_path = project_root / "artifacts" / "data_transformation" / "preprocessor.pkl"
        country_encoder_path = project_root / "artifacts" / "data_transformation" / "country_encoder.pkl"
        supplier_encoder_path = project_root / "artifacts" / "data_transformation" / "supplier_tier_encoder.pkl"
        
        if all(path.exists() for path in [model_path, preprocessor_path, country_encoder_path, supplier_encoder_path]):
            model = joblib.load(model_path)
            preprocessor = joblib.load(preprocessor_path)
            country_encoder = joblib.load(country_encoder_path)
            supplier_tier_encoder = joblib.load(supplier_encoder_path)
            logger.info("Model and preprocessors loaded successfully")
            return True
        else:
            logger.warning("Model files not found. Please run training first.")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

def predict_risk(supplier_data):
    """Predict risk score for supplier data"""
    try:
        # Create DataFrame
        df = pd.DataFrame([supplier_data])
        
        # Encode categorical features
        df['country'] = country_encoder.transform([df['country'].iloc[0]])[0]
        df['supplier_tier'] = supplier_tier_encoder.transform([df['supplier_tier'].iloc[0]])[0]
        
        # Prepare features in correct order
        feature_columns = [
            'financial_health_score', 'delivery_performance', 'quality_score',
            'price_volatility', 'geopolitical_risk', 'weather_impact_score',
            'lead_time_days', 'inventory_turnover', 'country', 'supplier_tier'
        ]
        
        X = df[feature_columns]
        
        # Scale numerical features
        numerical_features = [
            'financial_health_score', 'delivery_performance', 'quality_score',
            'price_volatility', 'geopolitical_risk', 'weather_impact_score',
            'lead_time_days', 'inventory_turnover'
        ]
        
        X_scaled = X.copy()
        X_scaled[numerical_features] = preprocessor.transform(X[numerical_features])
        
        # Make prediction
        risk_score = model.predict(X_scaled)[0]
        
        # Categorize risk
        if risk_score >= 70:
            risk_category = "High"
            risk_color = "danger"
        elif risk_score >= 40:
            risk_category = "Medium"
            risk_color = "warning"
        else:
            risk_category = "Low"
            risk_color = "success"
        
        return {
            'risk_score': float(risk_score),
            'risk_category': risk_category,
            'risk_color': risk_color,
            'prediction_timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return None

@app.route('/')
def index():
    """Home page"""
    model_loaded = model is not None
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page"""
    if not model:
        flash('Model not loaded. Please train the model first.', 'error')
        return redirect(url_for('train'))
    
    if request.method == 'POST':
        try:
            # Extract form data
            supplier_data = {
                'financial_health_score': float(request.form['financial_health_score']),
                'delivery_performance': float(request.form['delivery_performance']),
                'quality_score': float(request.form['quality_score']),
                'price_volatility': float(request.form['price_volatility']),
                'geopolitical_risk': float(request.form['geopolitical_risk']),
                'weather_impact_score': float(request.form['weather_impact_score']),
                'lead_time_days': float(request.form['lead_time_days']),
                'inventory_turnover': float(request.form['inventory_turnover']),
                'country': request.form['country'],
                'supplier_tier': request.form['supplier_tier']
            }
            
            # Make prediction
            result = predict_risk(supplier_data)
            
            if result:
                return render_template('predict.html', 
                                     prediction_result=result, 
                                     supplier_data=supplier_data)
            else:
                flash('Error making prediction. Please check your input values.', 'error')
                return render_template('predict.html')
                
        except Exception as e:
            flash(f'Error processing form: {str(e)}', 'error')
            return render_template('predict.html')
    
    return render_template('predict.html')

@app.route('/train')
def train():
    """Training page"""
    return render_template('train.html')

@app.route('/api/train', methods=['POST'])
def api_train():
    """API endpoint to start training"""
    try:
        logger.info("Starting training via web interface")
        
        # Initialize and run training pipeline
        training_pipeline = TrainingPipeline()
        pipeline_artifact = training_pipeline.run_pipeline()
        
        # Load the newly trained model
        load_trained_model()
        
        return jsonify({
            'success': True,
            'message': 'Training completed successfully',
            'r2_score': float(pipeline_artifact.pipeline_metrics['final_r2_score']),
            'model_path': str(pipeline_artifact.final_model_path),
            'duration': f"{pipeline_artifact.pipeline_duration:.2f} seconds"
        })
        
    except Exception as e:
        logger.error(f"Training error: {str(e)}")
        return jsonify({
            'success': False,
            'message': f'Training failed: {str(e)}'
        }), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        if not model:
            return jsonify({
                'success': False,
                'message': 'Model not loaded. Please train first.'
            }), 400
        
        result = predict_risk(data)
        
        if result:
            return jsonify({
                'success': True,
                'prediction': result
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Prediction failed'
            }), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/system-info')
def system_info():
    """System information page"""
    try:
        config_manager = ConfigurationManager()
        
        # Check model files
        model_files = [
            project_root / "artifacts" / "model_trainer" / "trained_model.pkl",
            project_root / "artifacts" / "data_transformation" / "preprocessor.pkl"
        ]
        
        file_status = {}
        for path in model_files:
            file_status[path.name] = {
                'exists': path.exists(),
                'size': f"{path.stat().st_size / 1024:.2f} KB" if path.exists() else "N/A",
                'modified': datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if path.exists() else "N/A"
            }
        
        system_data = {
            'project_root': str(project_root),
            'model_loaded': model is not None,
            'file_status': file_status,
            'features': {
                'numerical': ['financial_health_score', 'delivery_performance', 'quality_score',
                            'price_volatility', 'geopolitical_risk', 'weather_impact_score',
                            'lead_time_days', 'inventory_turnover'],
                'categorical': ['country', 'supplier_tier']
            }
        }
        
        return render_template('system_info.html', system_data=system_data)
        
    except Exception as e:
        flash(f'Error loading system information: {str(e)}', 'error')
        return redirect(url_for('index'))

if __name__ == '__main__':
    # Try to load existing model on startup
    logger.info("Starting Supply Chain Risk Prediction Web Application")
    load_trained_model()
    
    # Run the Flask app
    app.run(host='127.0.0.1', port=5000, debug=True)
