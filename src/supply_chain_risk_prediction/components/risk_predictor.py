import os
import pandas as pd
import numpy as np
from pathlib import Path
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import RiskPredictorConfig
from supply_chain_risk_prediction.utils.common import load_bin
import json


class RiskPredictor:
    """Risk predictor component for supply chain risk prediction"""
    
    def __init__(self, config: RiskPredictorConfig):
        self.config = config
        self.model = None
        self.preprocessor = None
        self.label_encoders = {}
        self.calibrator = None
        self.classifier = None
        self.classifier_thresholds = None  # (p33, p66) currently informational
        # Flag: optionally use classifier for category predictions
        use_cls_env = os.getenv('USE_CLASSIFIER_INFERENCE', '0').strip().lower()
        self.use_classifier_for_categories = use_cls_env in {'1', 'true', 'yes', 'on'}
        # Default thresholds for Low/Medium/High categories: <40 Low, 40-69 Medium, >=70 High
        self.thresholds = {'t1': 40.0, 't2': 70.0}
        self.feature_names = [
            'financial_health_score', 'delivery_performance', 'quality_score',
            'price_volatility', 'geopolitical_risk', 'weather_impact_score',
            'lead_time_days', 'inventory_turnover', 'country', 'supplier_tier'
        ]
    
    def load_model_and_preprocessor(self):
        """Load trained model and preprocessor"""
        try:
            logger.info("Loading trained model and preprocessor")
            
            # Load model
            self.model = load_bin(self.config.model_path)
            
            # Load preprocessor
            self.preprocessor = load_bin(self.config.preprocessor_path)
            
            # Load label encoders
            preprocessor_dir = os.path.dirname(self.config.preprocessor_path)
            
            # Try to load country and supplier_tier encoders
            for feature in ['country', 'supplier_tier']:
                encoder_path = os.path.join(preprocessor_dir, f"{feature}_encoder.pkl")
                if os.path.exists(encoder_path):
                    self.label_encoders[feature] = load_bin(encoder_path)
            
            logger.info("Model and preprocessor loaded successfully")
            # Try loading optimized thresholds near the model
            try:
                model_dir = os.path.dirname(self.config.model_path)
                thresholds_path = os.path.join(model_dir, 'thresholds.json')
                if os.path.exists(thresholds_path):
                    with open(thresholds_path, 'r') as f:
                        data = json.load(f)
                        t1 = float(data.get('t1', self.thresholds['t1']))
                        t2 = float(data.get('t2', self.thresholds['t2']))
                        # Ensure t1 < t2 and within 0..100
                        t1 = max(0.0, min(100.0, t1))
                        t2 = max(0.0, min(100.0, t2))
                        if t1 < t2:
                            self.thresholds = {'t1': t1, 't2': t2}
                            logger.info(f"Loaded optimized thresholds: t1={t1:.2f}, t2={t2:.2f}")
                # Optional: load calibrator if present
                calib_path = os.path.join(model_dir, 'calibrator.pkl')
                if os.path.exists(calib_path):
                    try:
                        self.calibrator = load_bin(calib_path)
                        logger.info("Loaded isotonic calibrator for prediction calibration")
                    except Exception as ce:
                        logger.warning(f"Failed to load calibrator.pkl: {ce}")
                # Optional: load trained classifier for category predictions
                clf_path = os.path.join(model_dir, 'trained_classifier.pkl')
                if os.path.exists(clf_path):
                    try:
                        self.classifier = load_bin(clf_path)
                        logger.info("Loaded trained_classifier.pkl for category inference")
                    except Exception as ce:
                        logger.warning(f"Failed to load trained_classifier.pkl: {ce}")
                clf_thr_path = os.path.join(model_dir, 'classifier_thresholds.json')
                if os.path.exists(clf_thr_path):
                    try:
                        with open(clf_thr_path, 'r') as f:
                            thr = json.load(f)
                            self.classifier_thresholds = (float(thr.get('p33', 0.0)), float(thr.get('p66', 100.0)))
                            logger.info(f"Loaded classifier thresholds p33={self.classifier_thresholds[0]:.2f}, p66={self.classifier_thresholds[1]:.2f}")
                    except Exception as ce:
                        logger.warning(f"Failed to load classifier_thresholds.json: {ce}")
            except Exception as e:
                logger.warning(f"Failed to load thresholds.json: {e}")
            
        except Exception as e:
            logger.error(f"Error loading model and preprocessor: {str(e)}")
            raise e
    
    def preprocess_input(self, input_data):
        """Preprocess input data for prediction"""
        try:
            # Convert to DataFrame if it's not already
            if isinstance(input_data, dict):
                input_df = pd.DataFrame([input_data])
            elif isinstance(input_data, pd.DataFrame):
                input_df = input_data.copy()
            else:
                raise ValueError("Input data must be a dictionary or DataFrame")
            
            logger.info(f"Input data shape: {input_df.shape}")
            logger.info(f"Input columns: {input_df.columns.tolist()}")
            
            # Ensure all required features are present
            missing_features = set(self.feature_names) - set(input_df.columns)
            if missing_features:
                logger.warning(f"Missing features: {missing_features}")
                # Fill missing features with default values
                for feature in missing_features:
                    if feature in ['financial_health_score', 'delivery_performance', 'quality_score']:
                        input_df[feature] = 75.0
                    elif feature in ['price_volatility', 'geopolitical_risk', 'weather_impact_score']:
                        input_df[feature] = 5.0
                    elif feature == 'lead_time_days':
                        input_df[feature] = 30.0
                    elif feature == 'inventory_turnover':
                        input_df[feature] = 6.0
                    elif feature == 'country':
                        input_df[feature] = 'USA'
                    elif feature == 'supplier_tier':
                        input_df[feature] = 'Tier_1'
            
            # Handle missing values in existing features
            numerical_features = [
                'financial_health_score', 'delivery_performance', 'quality_score',
                'price_volatility', 'geopolitical_risk', 'weather_impact_score',
                'lead_time_days', 'inventory_turnover'
            ]
            
            for feature in numerical_features:
                if feature in input_df.columns:
                    input_df[feature] = input_df[feature].fillna(input_df[feature].median())
            
            # Encode categorical features
            categorical_features = ['country', 'supplier_tier']
            for feature in categorical_features:
                if feature in input_df.columns and feature in self.label_encoders:
                    try:
                        input_df[feature] = self.label_encoders[feature].transform(input_df[feature].astype(str))
                    except ValueError as e:
                        logger.warning(f"Unknown category in {feature}: {e}")
                        # Use the first category as default
                        input_df[feature] = 0
            
            # Select and order features
            X = input_df[self.feature_names]
            
            # Scale features using preprocessor
            X_scaled = X.copy()
            X_scaled[numerical_features] = self.preprocessor.transform(X[numerical_features])
            
            return X_scaled
            
        except Exception as e:
            logger.error(f"Error preprocessing input data: {str(e)}")
            raise e
    
    def predict_risk_score(self, input_data):
        """Predict risk score for given input data"""
        try:
            # Load model if not already loaded
            if self.model is None:
                self.load_model_and_preprocessor()
            
            # Preprocess input data
            X_processed = self.preprocess_input(input_data)
            
            # Make prediction
            risk_scores = self.model.predict(X_processed)
            # Apply optional calibration
            if self.calibrator is not None:
                try:
                    risk_scores = self.calibrator.predict(risk_scores)
                except Exception as ce:
                    logger.warning(f"Calibration predict failed, using raw scores: {ce}")
            
            # Normalize scale: some models/calibrators output 0..1 probabilities
            try:
                max_val = float(np.nanmax(risk_scores)) if np.size(risk_scores) else 0.0
                min_val = float(np.nanmin(risk_scores)) if np.size(risk_scores) else 0.0
                if 0.0 <= min_val and max_val <= 1.000001:
                    risk_scores = risk_scores * 100.0
                    logger.info("Scaled risk scores from 0..1 to 0..100")
            except Exception as se:
                logger.warning(f"Risk score scaling check failed: {se}")
            # Ensure scores are within valid range
            risk_scores = np.clip(risk_scores, 0, 100)
            
            logger.info(f"Risk prediction completed for {len(risk_scores)} samples")
            
            return risk_scores
            
        except Exception as e:
            logger.error(f"Error predicting risk score: {str(e)}")
            raise e
    
    def predict_risk_category(self, risk_scores):
        """Convert risk scores to categories using thresholds: <40 Low, 40-69 Medium, >=70 High"""
        try:
            if self.use_classifier_for_categories and self.classifier is not None:
                logger.warning("predict_risk_category called with scores while classifier inference is enabled; falling back to threshold mapping.")
            # Use consistent thresholds: 40 and 70
            categories = []
            for score in risk_scores:
                if score >= 70:
                    categories.append("High")
                elif score >= 40:
                    categories.append("Medium")
                else:
                    categories.append("Low")
            
            return categories
            
        except Exception as e:
            logger.error(f"Error categorizing risk scores: {str(e)}")
            raise e
    
    def get_risk_insights(self, input_data, risk_score):
        """Generate risk insights and recommendations"""
        try:
            insights = {
                'risk_score': float(risk_score),
                'risk_category': None,
                'key_risk_factors': [],
                'recommendations': []
            }
            
            # Convert input_data to dict if it's DataFrame
            if isinstance(input_data, pd.DataFrame):
                data_dict = input_data.iloc[0].to_dict()
            else:
                data_dict = input_data
            
            # Derive category using classifier if enabled, else thresholds over score
            if self.use_classifier_for_categories and self.classifier is not None:
                try:
                    X_proc = self.preprocess_input(data_dict)
                    cls_idx = int(self.classifier.predict(X_proc)[0])
                    insights['risk_category'] = ["Low", "Medium", "High"][max(0, min(2, cls_idx))]
                except Exception as ce:
                    logger.warning(f"Classifier category prediction failed; using thresholds: {ce}")
                    insights['risk_category'] = self.predict_risk_category([risk_score])[0]
            else:
                insights['risk_category'] = self.predict_risk_category([risk_score])[0]

            # Analyze key risk factors
            if data_dict.get('financial_health_score', 75) < 50:
                insights['key_risk_factors'].append("Poor financial health")
                insights['recommendations'].append("Monitor supplier financial stability closely")
            
            if data_dict.get('delivery_performance', 85) < 70:
                insights['key_risk_factors'].append("Poor delivery performance")
                insights['recommendations'].append("Develop backup suppliers or increase safety stock")
            
            if data_dict.get('quality_score', 80) < 60:
                insights['key_risk_factors'].append("Quality issues")
                insights['recommendations'].append("Implement quality improvement programs")
            
            if data_dict.get('geopolitical_risk', 5) > 7:
                insights['key_risk_factors'].append("High geopolitical risk")
                insights['recommendations'].append("Diversify supplier base across different regions")
            
            if data_dict.get('lead_time_days', 30) > 60:
                insights['key_risk_factors'].append("Long lead times")
                insights['recommendations'].append("Consider local suppliers or increase inventory buffers")
            
            if data_dict.get('price_volatility', 2) > 5:
                insights['key_risk_factors'].append("High price volatility")
                insights['recommendations'].append("Negotiate price stabilization mechanisms")
            
            # Add general recommendations based on risk category
            if insights['risk_category'] == "High":
                insights['recommendations'].extend([
                    "Immediate supplier review required",
                    "Develop contingency plans",
                    "Consider supplier audit"
                ])
            elif insights['risk_category'] == "Medium":
                insights['recommendations'].extend([
                    "Monitor supplier performance closely",
                    "Consider supplier development programs"
                ])
            else:
                insights['recommendations'].append("Continue regular monitoring")
            
            return insights
            
        except Exception as e:
            logger.error(f"Error generating risk insights: {str(e)}")
            raise e
    
    def predict_batch(self, input_file_path, output_file_path):
        """Predict risk scores for batch of suppliers"""
        try:
            logger.info(f"Starting batch prediction for {input_file_path}")
            
            # Read input data
            input_df = pd.read_csv(input_file_path)
            
            # Make predictions
            risk_scores = self.predict_risk_score(input_df)
            if self.use_classifier_for_categories and self.classifier is not None:
                try:
                    X_proc = self.preprocess_input(input_df)
                    cls_idx = self.classifier.predict(X_proc)
                    mapping = np.array(["Low", "Medium", "High"])
                    risk_categories = mapping[np.clip(cls_idx.astype(int), 0, 2)]
                except Exception as ce:
                    logger.warning(f"Classifier batch category prediction failed; using thresholds: {ce}")
                    risk_categories = self.predict_risk_category(risk_scores)
            else:
                risk_categories = self.predict_risk_category(risk_scores)
            
            # Add predictions to dataframe
            result_df = input_df.copy()
            result_df['predicted_risk_score'] = risk_scores
            result_df['predicted_risk_category'] = risk_categories
            
            # Save results
            result_df.to_csv(output_file_path, index=False)
            
            logger.info(f"Batch prediction completed. Results saved to {output_file_path}")
            
            return output_file_path
            
        except Exception as e:
            logger.error(f"Error in batch prediction: {str(e)}")
            raise e
    
    def predict_single(self, supplier_data):
        """Predict risk for a single supplier with detailed insights"""
        try:
            logger.info("Starting single supplier risk prediction")
            
            # Make prediction
            risk_score = self.predict_risk_score(supplier_data)[0]
            
            # Get insights
            insights = self.get_risk_insights(supplier_data, risk_score)
            
            logger.info(f"Risk prediction completed. Score: {risk_score:.2f}, Category: {insights['risk_category']}")
            
            return insights
            
        except Exception as e:
            logger.error(f"Error in single prediction: {str(e)}")
            raise e
