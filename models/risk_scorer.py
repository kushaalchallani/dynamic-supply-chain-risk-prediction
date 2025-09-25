"""
Supply Chain Risk Scoring Model

This module implements the core risk scoring functionality for supply chain disruption prediction.
It includes feature engineering, model training, and risk score calculation.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import joblib
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SupplyChainRiskScorer:
    """
    Main class for supply chain risk prediction and scoring.
    
    Handles feature engineering, model training, and risk score calculation
    for supply chain disruption events.
    """
    
    def __init__(self, model_type: str = 'ensemble'):
        """
        Initialize the risk scorer.
        
        Args:
            model_type (str): Type of model to use ('rf', 'xgb', 'logistic', 'ensemble')
        """
        self.model_type = model_type
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        self.is_trained = False
        
        # Risk scoring parameters
        self.risk_weights = {
            'weather': 0.25,
            'geopolitical': 0.30,
            'economic': 0.20,
            'operational': 0.15,
            'supplier': 0.10
        }
        
        # Initialize models
        self._init_models()
    
    def _init_models(self):
        """Initialize ML models based on model type."""
        if self.model_type == 'rf' or self.model_type == 'ensemble':
            self.models['rf'] = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        
        if self.model_type == 'xgb' or self.model_type == 'ensemble':
            self.models['xgb'] = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
        
        if self.model_type == 'logistic' or self.model_type == 'ensemble':
            self.models['logistic'] = LogisticRegression(
                random_state=42,
                max_iter=1000
            )
        
        if self.model_type == 'gbm' or self.model_type == 'ensemble':
            self.models['gbm'] = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
    
    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from raw supply chain data.
        
        Args:
            data (pd.DataFrame): Raw supply chain data
            
        Returns:
            pd.DataFrame: Engineered features
        """
        logger.info("Engineering features...")
        
        # Copy data to avoid modifying original
        df = data.copy()
        
        # Time-based features
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['month'] = df['timestamp'].dt.month
            df['quarter'] = df['timestamp'].dt.quarter
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Weather risk features
        if 'weather_severity' in df.columns:
            df['weather_risk_score'] = df['weather_severity'] * self.risk_weights['weather']
        
        # Geographic features
        if 'latitude' in df.columns and 'longitude' in df.columns:
            # Distance from major shipping routes (simplified)
            df['distance_to_suez'] = np.sqrt((df['latitude'] - 30.0444) ** 2 + (df['longitude'] - 32.3438) ** 2)
            df['distance_to_panama'] = np.sqrt((df['latitude'] - 9.0820) ** 2 + (df['longitude'] - -79.6805) ** 2)
            df['coastal_proximity'] = np.minimum(df['distance_to_suez'], df['distance_to_panama'])
        
        # Supplier risk features
        if 'supplier_tier' in df.columns:
            # Create supplier risk mapping
            supplier_risk_map = {1: 0.1, 2: 0.3, 3: 0.6, 4: 0.9}
            df['supplier_risk'] = df['supplier_tier'].map(supplier_risk_map).fillna(0.5)
        
        # Economic indicators
        if 'gdp_growth' in df.columns:
            df['economic_stability'] = np.where(df['gdp_growth'] > 2, 0.2, 
                                               np.where(df['gdp_growth'] > 0, 0.5, 0.8))
        
        # Trade volume anomaly features
        if 'trade_volume' in df.columns:
            df['trade_volume_ma'] = df['trade_volume'].rolling(window=7).mean()
            df['trade_volume_anomaly'] = np.abs(df['trade_volume'] - df['trade_volume_ma']) / df['trade_volume_ma']
            df['trade_volume_anomaly'].fillna(0, inplace=True)
        
        # Interaction features
        if 'weather_severity' in df.columns and 'supplier_risk' in df.columns:
            df['weather_supplier_interaction'] = df['weather_severity'] * df['supplier_risk']
        
        logger.info(f"Engineered {len(df.columns)} features")
        return df
    
    def prepare_data(self, data: pd.DataFrame, target_column: str = 'disruption_risk') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for training by encoding categorical variables and scaling.
        
        Args:
            data (pd.DataFrame): Input data with features
            target_column (str): Name of target column
            
        Returns:
            Tuple[pd.DataFrame, pd.Series]: Prepared features and target
        """
        logger.info("Preparing data for training...")
        
        # Separate features and target
        if target_column in data.columns:
            X = data.drop(columns=[target_column])
            y = data[target_column]
        else:
            X = data.copy()
            y = None
        
        # Remove datetime columns that can't be scaled
        datetime_columns = X.select_dtypes(include=['datetime64']).columns
        X = X.drop(columns=datetime_columns)
        
        # Handle categorical variables
        categorical_columns = X.select_dtypes(include=['object']).columns
        
        for col in categorical_columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                # Handle unseen categories
                X[col] = X[col].astype(str)
                known_labels = self.label_encoders[col].classes_
                X[col] = X[col].apply(lambda x: x if x in known_labels else 'unknown')
                
                if 'unknown' not in known_labels:
                    # Add 'unknown' category
                    self.label_encoders[col].classes_ = np.append(known_labels, 'unknown')
                
                X[col] = self.label_encoders[col].transform(X[col])
        
        # Handle missing values
        X = X.fillna(X.mean(numeric_only=True))
        
        # Scale features
        if not hasattr(self.scaler, 'scale_'):
            X_scaled = pd.DataFrame(
                self.scaler.fit_transform(X),
                columns=X.columns,
                index=X.index
            )
        else:
            X_scaled = pd.DataFrame(
                self.scaler.transform(X),
                columns=X.columns,
                index=X.index
            )
        
        self.feature_columns = X_scaled.columns.tolist()
        
        return X_scaled, y
    
    def train(self, data: pd.DataFrame, target_column: str = 'disruption_risk') -> Dict[str, Any]:
        """
        Train the risk scoring models.
        
        Args:
            data (pd.DataFrame): Training data
            target_column (str): Target column name
            
        Returns:
            Dict[str, Any]: Training results and metrics
        """
        logger.info("Starting model training...")
        
        # Engineer features
        data_engineered = self.engineer_features(data)
        
        # Prepare data
        X, y = self.prepare_data(data_engineered, target_column)
        
        if y is None:
            raise ValueError(f"Target column '{target_column}' not found in data")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train models
        results = {}
        
        for name, model in self.models.items():
            logger.info(f"Training {name} model...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Evaluate model
            train_score = model.score(X_train, y_train)
            test_score = model.score(X_test, y_test)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            results[name] = {
                'train_accuracy': train_score,
                'test_accuracy': test_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': model.predict(X_test),
                'probabilities': model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
            }
            
            logger.info(f"{name} - Train: {train_score:.3f}, Test: {test_score:.3f}, CV: {cv_scores.mean():.3f}±{cv_scores.std():.3f}")
        
        self.is_trained = True
        logger.info("Model training completed!")
        
        return results
    
    def predict_risk(self, data: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Predict risk scores for new data.
        
        Args:
            data (pd.DataFrame): Input data for prediction
            
        Returns:
            Dict[str, np.ndarray]: Risk predictions from each model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Engineer features
        data_engineered = self.engineer_features(data)
        
        # Prepare data
        X, _ = self.prepare_data(data_engineered)
        
        # Make predictions
        predictions = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                # Get probability of high risk class
                proba = model.predict_proba(X)
                predictions[name] = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
            else:
                predictions[name] = model.predict(X)
        
        return predictions
    
    def calculate_composite_risk_score(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Calculate composite risk score from ensemble predictions.
        
        Args:
            predictions (Dict[str, np.ndarray]): Predictions from different models
            
        Returns:
            np.ndarray: Composite risk scores
        """
        if not predictions:
            return np.array([])
        
        # Equal weight ensemble for now
        scores = np.array(list(predictions.values()))
        composite_score = np.mean(scores, axis=0)
        
        return composite_score
    
    def get_feature_importance(self) -> Dict[str, Dict[str, float]]:
        """
        Get feature importance from trained models.
        
        Returns:
            Dict[str, Dict[str, float]]: Feature importance for each model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained to get feature importance")
        
        importance_dict = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance_dict[name] = dict(zip(
                    self.feature_columns,
                    model.feature_importances_
                ))
            elif hasattr(model, 'coef_'):
                # For logistic regression
                importance_dict[name] = dict(zip(
                    self.feature_columns,
                    np.abs(model.coef_[0])
                ))
        
        return importance_dict
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("No trained model to save")
        
        model_data = {
            'models': self.models,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns,
            'model_type': self.model_type,
            'risk_weights': self.risk_weights
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to load the model from
        """
        model_data = joblib.load(filepath)
        
        self.models = model_data['models']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_columns = model_data['feature_columns']
        self.model_type = model_data['model_type']
        self.risk_weights = model_data['risk_weights']
        self.is_trained = True
        
        logger.info(f"Model loaded from {filepath}")


def create_risk_categories(scores: np.ndarray) -> np.ndarray:
    """
    Categorize risk scores into risk levels.
    
    Args:
        scores (np.ndarray): Risk scores (0-1)
        
    Returns:
        np.ndarray: Risk categories ('Low', 'Medium', 'High', 'Critical')
    """
    categories = np.empty(len(scores), dtype='<U8')
    categories[scores < 0.25] = 'Low'
    categories[(scores >= 0.25) & (scores < 0.5)] = 'Medium'
    categories[(scores >= 0.5) & (scores < 0.75)] = 'High'
    categories[scores >= 0.75] = 'Critical'
    
    return categories


if __name__ == "__main__":
    # Example usage
    logger.info("Supply Chain Risk Scorer - Example Usage")
    
    # This would typically be replaced with real data loading
    logger.info("Use this class by importing and creating an instance:")
    logger.info("scorer = SupplyChainRiskScorer(model_type='ensemble')")
    logger.info("results = scorer.train(your_training_data)")
    logger.info("predictions = scorer.predict_risk(new_data)")