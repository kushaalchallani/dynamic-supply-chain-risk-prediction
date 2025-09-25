import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import DataTransformationConfig
from supply_chain_risk_prediction.utils.common import save_bin, create_directories


class DataTransformation:
    """Data transformation component for supply chain risk prediction"""
    
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        self.scaler = StandardScaler()
        self.label_encoders = {}
    
    def get_data_transformer_object(self):
        """Create and return data transformation pipeline"""
        try:
            # Define numerical and categorical features
            numerical_features = [
                'financial_health_score', 'delivery_performance', 'quality_score',
                'price_volatility', 'geopolitical_risk', 'weather_impact_score',
                'lead_time_days', 'inventory_turnover'
            ]
            
            categorical_features = [
                'country', 'supplier_tier'
            ]
            
            logger.info(f"Numerical features: {numerical_features}")
            logger.info(f"Categorical features: {categorical_features}")
            
            return numerical_features, categorical_features
            
        except Exception as e:
            logger.error(f"Error creating data transformer: {str(e)}")
            raise e
    
    def initiate_data_transformation(self, train_path, test_path=None):
        """Transform the data for model training"""
        try:
            logger.info("Starting data transformation")
            
            # Read data
            train_df = pd.read_csv(train_path)
            
            if test_path:
                test_df = pd.read_csv(test_path)
            else:
                # Split the data if test path not provided
                train_df, test_df = train_test_split(
                    train_df, 
                    test_size=self.config.test_size, 
                    random_state=42,
                    stratify=pd.cut(train_df['risk_score'], bins=3, labels=['Low', 'Medium', 'High'])
                )
            
            logger.info(f"Train data shape: {train_df.shape}")
            logger.info(f"Test data shape: {test_df.shape}")
            
            # Get feature lists
            numerical_features, categorical_features = self.get_data_transformer_object()
            
            # Handle missing values
            train_df = train_df.fillna({
                'financial_health_score': train_df['financial_health_score'].median(),
                'delivery_performance': train_df['delivery_performance'].median(),
                'quality_score': train_df['quality_score'].median(),
                'price_volatility': train_df['price_volatility'].median(),
                'geopolitical_risk': train_df['geopolitical_risk'].median(),
                'weather_impact_score': train_df['weather_impact_score'].median(),
                'lead_time_days': train_df['lead_time_days'].median(),
                'inventory_turnover': train_df['inventory_turnover'].median()
            })
            
            test_df = test_df.fillna({
                'financial_health_score': train_df['financial_health_score'].median(),
                'delivery_performance': train_df['delivery_performance'].median(),
                'quality_score': train_df['quality_score'].median(),
                'price_volatility': train_df['price_volatility'].median(),
                'geopolitical_risk': train_df['geopolitical_risk'].median(),
                'weather_impact_score': train_df['weather_impact_score'].median(),
                'lead_time_days': train_df['lead_time_days'].median(),
                'inventory_turnover': train_df['inventory_turnover'].median()
            })
            
            # Encode categorical features
            for feature in categorical_features:
                if feature in train_df.columns:
                    le = LabelEncoder()
                    train_df[feature] = le.fit_transform(train_df[feature].astype(str))
                    test_df[feature] = le.transform(test_df[feature].astype(str))
                    self.label_encoders[feature] = le
            
            # Prepare features and target
            feature_columns = numerical_features + categorical_features
            X_train = train_df[feature_columns]
            y_train = train_df['risk_score']
            
            X_test = test_df[feature_columns]
            y_test = test_df['risk_score']
            
            # Scale numerical features
            X_train_scaled = X_train.copy()
            X_test_scaled = X_test.copy()
            
            X_train_scaled[numerical_features] = self.scaler.fit_transform(X_train[numerical_features])
            X_test_scaled[numerical_features] = self.scaler.transform(X_test[numerical_features])
            
            logger.info(f"Feature columns: {feature_columns}")
            logger.info(f"X_train shape: {X_train_scaled.shape}")
            logger.info(f"X_test shape: {X_test_scaled.shape}")
            
            # Create directories
            create_directories([self.config.root_dir])
            
            # Save transformed data
            train_arr = np.c_[X_train_scaled, y_train]
            test_arr = np.c_[X_test_scaled, y_test]
            
            # Save arrays
            np.save(self.config.train_data_path, train_arr)
            np.save(self.config.test_data_path, test_arr)
            
            # Save preprocessor objects
            save_bin(self.scaler, self.config.preprocessor_obj_file_path)
            
            # Save label encoders
            for feature, encoder in self.label_encoders.items():
                encoder_path = os.path.join(self.config.root_dir, f"{feature}_encoder.pkl")
                save_bin(encoder, encoder_path)
            
            logger.info("Data transformation completed successfully")
            
            return (
                train_arr,
                test_arr,
                self.config.preprocessor_obj_file_path
            )
            
        except Exception as e:
            logger.error(f"Error in data transformation: {str(e)}")
            raise e
    
    def transform_new_data(self, data_df):
        """Transform new data using fitted preprocessor"""
        try:
            # Get feature lists
            numerical_features, categorical_features = self.get_data_transformer_object()
            
            # Handle missing values
            for feature in numerical_features:
                if feature in data_df.columns:
                    data_df[feature] = data_df[feature].fillna(data_df[feature].median())
            
            # Encode categorical features
            for feature in categorical_features:
                if feature in data_df.columns and feature in self.label_encoders:
                    data_df[feature] = self.label_encoders[feature].transform(data_df[feature].astype(str))
            
            # Scale numerical features
            feature_columns = numerical_features + categorical_features
            X = data_df[feature_columns]
            X_scaled = X.copy()
            X_scaled[numerical_features] = self.scaler.transform(X[numerical_features])
            
            return X_scaled
            
        except Exception as e:
            logger.error(f"Error transforming new data: {str(e)}")
            raise e
