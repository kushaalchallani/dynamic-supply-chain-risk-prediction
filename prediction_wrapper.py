#!/usr/bin/env python3
"""
Compatible prediction wrapper that matches the expected API
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class CustomDataPredictor:
    """Compatible predictor that uses our trained model"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.country_encoder = None
        self.tier_encoder = None
        self.feature_columns = None
        self._load_model()
    
    def _load_model(self):
        """Load the trained model and preprocessors"""
        try:
            model_dir = Path("artifacts/model_trainer")
            transform_dir = Path("artifacts/data_transformation")
            
            # Load model
            self.model = joblib.load(model_dir / "trained_model.pkl")
            
            # Load preprocessors
            self.scaler = joblib.load(transform_dir / "preprocessor.pkl")
            self.country_encoder = joblib.load(transform_dir / "country_encoder.pkl")
            self.tier_encoder = joblib.load(transform_dir / "supplier_tier_encoder.pkl")
            self.feature_columns = joblib.load(transform_dir / "feature_columns.pkl")
            
            logger.info("Successfully loaded trained model and preprocessors")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def validate_input_data(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate input data format
        """
        errors = []
        
        # Basic validation - check for reasonable values
        if 'financial_health_score' in input_data:
            val = input_data['financial_health_score']
            if not isinstance(val, (int, float)) or val < 0 or val > 100:
                errors.append("financial_health_score must be between 0 and 100")
        
        return {
            'valid': len(errors) == 0,
            'errors': errors
        }
    
    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict risk score from input data
        Maps web app feature names to model feature names
        """
        try:
            # Map web-friendly names to training feature names
            # Web/UI synonyms -> model/training columns
            feature_mapping = {
                'financial_health_score': 'financial_health',
                'inventory_turnover': 'annual_volume',
                'lead_time_days': 'lead_time',
                'weather_impact_score': 'weather_risk',
            }

            # Create base feature dict with defaults (training column names)
            # Keep this aligned with feature_columns saved during training
            model_features = {
                'annual_volume': 2_000_000.0,
                'delivery_performance': 85.0,
                'quality_score': 80.0,
                'financial_health': 75.0,
                'geopolitical_risk': 15.0,
                'weather_risk': 10.0,
                # Optional route-aware features (present after route-aware retraining)
                'route_max_weather_risk': 12.0,
                'route_distance_km': 1000.0,
                'route_waypoint_count': 4.0,
                'lead_time': 20.0,
                'price_volatility': 8.0,
                # Encoded categorical placeholders; will be set below
                'country_encoded': 0,
                'tier_encoded': 0,
            }
            
            # Update with mapped input data (web-friendly -> training names)
            for web_feature, model_feature in feature_mapping.items():
                if web_feature in input_data:
                    model_features[model_feature] = float(input_data[web_feature])
            
            # Also check for direct model feature names in input
            for feature in model_features.keys():
                if feature in input_data:
                    model_features[feature] = float(input_data[feature])
            
            # Handle categorical features
            country = str(input_data.get('country', 'USA'))
            supplier_tier = str(input_data.get('supplier_tier', input_data.get('tier', 'Tier 1')))
            
            # Encode categorical features (handle unseen values and empty classes)
            def _safe_encode(encoder, value: str, fallback: str) -> int:
                try:
                    return int(encoder.transform([value])[0])
                except Exception:
                    # Fallback to provided label if available in classes_
                    try:
                        return int(encoder.transform([fallback])[0])
                    except Exception:
                        # Final fallback to 0 if encoder has classes_
                        try:
                            if hasattr(encoder, 'classes_') and len(encoder.classes_) > 0:
                                # Map to first known class index
                                return int(encoder.transform([encoder.classes_[0]])[0])
                        except Exception:
                            pass
                        logger.warning("Encoder fallback to 0 due to unseen/empty classes")
                        return 0

            country_encoded = _safe_encode(self.country_encoder, country, 'USA')
            if country not in getattr(self.country_encoder, 'classes_', []):
                logger.warning(f"Unknown country '{country}', using fallback")

            tier_encoded = _safe_encode(self.tier_encoder, supplier_tier, 'Tier 1')
            if supplier_tier not in getattr(self.tier_encoder, 'classes_', []):
                logger.warning(f"Unknown tier '{supplier_tier}', using fallback")
            
            model_features['country_encoded'] = int(country_encoded)
            model_features['tier_encoded'] = int(tier_encoded)
            
            # Create DataFrame for prediction
            feature_vector = pd.DataFrame([model_features])
            
            # Ensure columns are in the same order as training
            # If new model expects extra route features, they will be in self.feature_columns.
            # Fill any missing columns with zeros/defaults and drop extras safely.
            for col in self.feature_columns:
                if col not in feature_vector.columns:
                    feature_vector[col] = 0.0
            feature_vector = feature_vector[self.feature_columns]
            
            # Scale features
            feature_vector_scaled = self.scaler.transform(feature_vector)
            
            # Make prediction
            risk_score = self.model.predict(feature_vector_scaled)[0]
            
            # Ensure risk score is in valid range
            risk_score = max(0.0, min(100.0, float(risk_score)))
            
            # Determine risk category
            if risk_score <= 25:
                risk_category = "Low"
            elif risk_score <= 50:
                risk_category = "Medium"
            elif risk_score <= 75:
                risk_category = "High"
            else:
                risk_category = "Critical"
            
            return {
                'risk_score': risk_score,
                'risk_category': risk_category,
                'success': True,
                'features_used': model_features
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'risk_score': 50.0,  # Default moderate risk
                'risk_category': 'Medium',
                'success': False,
                'error': str(e)
            }
    
    def predict_from_dict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Alias for predict method to match expected API
        """
        return self.predict(input_data)

# Create singleton instance for web app
predictor_instance = None

def get_predictor():
    """Get or create predictor instance"""
    global predictor_instance
    if predictor_instance is None:
        predictor_instance = CustomDataPredictor()
    return predictor_instance