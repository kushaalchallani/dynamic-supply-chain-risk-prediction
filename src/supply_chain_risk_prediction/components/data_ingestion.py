import os
import pandas as pd
import numpy as np
from pathlib import Path
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import DataIngestionConfig
from supply_chain_risk_prediction.utils.common import create_directories


class DataIngestion:
    """Data ingestion component for supply chain risk prediction"""
    
    def __init__(self, config: DataIngestionConfig):
        self.config = config
    
    def download_file(self):
        """Download data from source URL (placeholder for future implementation)"""
        try:
            # For now, we'll create synthetic data
            logger.info("Creating synthetic supply chain data...")
            
            # Generate synthetic supply chain data
            np.random.seed(42)
            n_samples = 1000
            
            data = {
                'supplier_id': [f'SUP_{i:04d}' for i in range(n_samples)],
                'supplier_name': [f'Supplier_{i}' for i in range(n_samples)],
                'country': np.random.choice(['China', 'USA', 'Germany', 'India', 'Japan', 'Mexico'], n_samples),
                'supplier_tier': np.random.choice(['Tier_1', 'Tier_2', 'Tier_3'], n_samples),
                'financial_health_score': np.random.normal(75, 15, n_samples).clip(0, 100),
                'delivery_performance': np.random.normal(85, 10, n_samples).clip(0, 100),
                'quality_score': np.random.normal(80, 12, n_samples).clip(0, 100),
                'price_volatility': np.random.exponential(2, n_samples),
                'geopolitical_risk': np.random.uniform(0, 10, n_samples),
                'weather_impact_score': np.random.uniform(0, 8, n_samples),
                'lead_time_days': np.random.normal(30, 10, n_samples).clip(1, 90),
                'inventory_turnover': np.random.normal(6, 2, n_samples).clip(1, 20),
                'risk_score': np.random.uniform(0, 100, n_samples)
            }
            
            df = pd.DataFrame(data)
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(self.config.local_data_file), exist_ok=True)
            
            # Save the data
            df.to_csv(self.config.local_data_file, index=False)
            logger.info(f"Synthetic data created and saved to {self.config.local_data_file}")
            
        except Exception as e:
            logger.error(f"Error in data download: {str(e)}")
            raise e
    
    def extract_data(self):
        """Extract and prepare data for further processing"""
        try:
            # Read the data
            df = pd.read_csv(self.config.local_data_file)
            
            # Basic data validation
            logger.info(f"Data shape: {df.shape}")
            logger.info(f"Data columns: {df.columns.tolist()}")
            
            # Check for missing values
            missing_values = df.isnull().sum()
            if missing_values.sum() > 0:
                logger.warning(f"Missing values found: \n{missing_values[missing_values > 0]}")
            
            # Save extracted data to unzip directory
            extract_path = os.path.join(self.config.unzip_dir, "extracted_data.csv")
            df.to_csv(extract_path, index=False)
            
            logger.info(f"Data extracted successfully to {extract_path}")
            return extract_path
            
        except Exception as e:
            logger.error(f"Error in data extraction: {str(e)}")
            raise e
    
    def initiate_data_ingestion(self):
        """Main method to initiate data ingestion process"""
        try:
            logger.info("Starting data ingestion process")
            
            # Create root directory
            create_directories([self.config.root_dir])
            
            # Download/create data
            self.download_file()
            
            # Extract data
            extracted_data_path = self.extract_data()
            
            logger.info("Data ingestion completed successfully")
            return extracted_data_path
            
        except Exception as e:
            logger.error(f"Error in data ingestion: {str(e)}")
            raise e
