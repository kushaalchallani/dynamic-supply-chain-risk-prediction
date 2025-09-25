"""
Synthetic Data Generation for Supply Chain Risk Prediction

This module generates realistic synthetic data for training and testing supply chain
risk prediction models when historical disruption data is not available.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
from typing import List, Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """
    Generate synthetic supply chain disruption data for model training.
    
    Creates realistic data including weather events, geopolitical risks,
    supplier information, trade volumes, and disruption outcomes.
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize the synthetic data generator.
        
        Args:
            seed (int): Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
        # Define realistic data parameters
        self.countries = [
            'China', 'Germany', 'United States', 'Japan', 'United Kingdom',
            'France', 'Netherlands', 'South Korea', 'Italy', 'Singapore',
            'Canada', 'Belgium', 'India', 'Spain', 'Taiwan', 'Australia',
            'Brazil', 'Mexico', 'Russia', 'Thailand'
        ]
        
        self.ports = {
            'Shanghai': (31.2304, 121.4737),
            'Singapore': (1.2966, 103.7764),
            'Rotterdam': (51.9244, 4.4777),
            'Hamburg': (53.5511, 9.9937),
            'Los Angeles': (33.7701, -118.1937),
            'Long Beach': (33.7701, -118.1937),
            'Dubai': (25.2048, 55.2708),
            'Hong Kong': (22.3193, 114.1694),
            'Busan': (35.1796, 129.0756),
            'Antwerp': (51.2093, 4.4014)
        }
        
        self.commodities = [
            'Electronics', 'Automotive Parts', 'Textiles', 'Chemicals',
            'Food Products', 'Raw Materials', 'Machinery', 'Pharmaceuticals',
            'Energy Products', 'Consumer Goods'
        ]
        
        self.risk_events = [
            'Typhoon', 'Hurricane', 'Earthquake', 'Flood', 'Strike',
            'Port Congestion', 'Factory Fire', 'Cyber Attack', 'Trade War',
            'Political Unrest', 'Pandemic', 'Supply Shortage', 'Currency Crisis'
        ]
    
    def generate_weather_data(self, n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic weather-related risk data.
        
        Args:
            n_samples (int): Number of samples to generate
            
        Returns:
            pd.DataFrame: Weather risk data
        """
        weather_data = []
        
        for _ in range(n_samples):
            # Generate seasonal patterns
            month = np.random.randint(1, 13)
            
            # Higher typhoon/hurricane risk in certain seasons
            if month in [6, 7, 8, 9, 10]:  # Hurricane/typhoon season
                weather_severity = np.random.beta(2, 3) * 10  # Skewed towards higher values
                event_type = np.random.choice(['Typhoon', 'Hurricane', 'Flood'], p=[0.4, 0.4, 0.2])
            else:
                weather_severity = np.random.beta(1, 4) * 10  # Skewed towards lower values
                event_type = np.random.choice(['Clear', 'Light Rain', 'Storm', 'Flood'], p=[0.5, 0.3, 0.15, 0.05])
            
            weather_data.append({
                'month': month,
                'weather_severity': weather_severity,
                'weather_event': event_type,
                'wind_speed': np.random.exponential(scale=15) if event_type in ['Typhoon', 'Hurricane'] else np.random.gamma(2, 3),
                'precipitation': np.random.gamma(2, 2) if event_type in ['Flood', 'Hurricane', 'Typhoon'] else np.random.exponential(1)
            })
        
        return pd.DataFrame(weather_data)
    
    def generate_geopolitical_data(self, n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic geopolitical risk data.
        
        Args:
            n_samples (int): Number of samples to generate
            
        Returns:
            pd.DataFrame: Geopolitical risk data
        """
        geo_data = []
        
        for _ in range(n_samples):
            country = np.random.choice(self.countries)
            
            # Some countries have higher political risk
            high_risk_countries = ['Russia', 'China', 'Brazil', 'India', 'Mexico']
            base_risk = 0.6 if country in high_risk_countries else 0.3
            
            political_stability = max(0, min(10, np.random.normal(base_risk * 10, 2)))
            trade_relations = np.random.uniform(3, 9)
            
            # Generate risk events with country-specific probabilities
            if political_stability > 7:
                risk_event = np.random.choice(['Trade War', 'Political Unrest', 'Currency Crisis'], p=[0.4, 0.4, 0.2])
            elif political_stability > 5:
                risk_event = np.random.choice(['Strike', 'Political Unrest', 'None'], p=[0.3, 0.2, 0.5])
            else:
                risk_event = 'None'
            
            geo_data.append({
                'country': country,
                'political_stability': political_stability,
                'trade_relations': trade_relations,
                'gdp_growth': np.random.normal(2.5, 1.5),
                'currency_volatility': np.random.exponential(scale=0.1),
                'geopolitical_event': risk_event
            })
        
        return pd.DataFrame(geo_data)
    
    def generate_supplier_data(self, n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic supplier information.
        
        Args:
            n_samples (int): Number of samples to generate
            
        Returns:
            pd.DataFrame: Supplier data
        """
        supplier_data = []
        
        for i in range(n_samples):
            supplier_tier = np.random.choice([1, 2, 3, 4], p=[0.2, 0.3, 0.35, 0.15])
            supplier_country = np.random.choice(self.countries)
            
            # Tier 1 suppliers are more reliable
            reliability_base = {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6}[supplier_tier]
            reliability = max(0, min(1, np.random.normal(reliability_base, 0.1)))
            
            # Financial health correlates with tier
            financial_health = max(0, min(10, np.random.normal(10 - supplier_tier, 1)))
            
            supplier_data.append({
                'supplier_id': f'SUP_{i:05d}',
                'supplier_tier': supplier_tier,
                'supplier_country': supplier_country,
                'supplier_reliability': reliability,
                'financial_health': financial_health,
                'years_partnership': np.random.randint(1, 20),
                'certification_score': np.random.uniform(5, 10),
                'backup_suppliers': np.random.randint(0, 5)
            })
        
        return pd.DataFrame(supplier_data)
    
    def generate_trade_data(self, n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic trade and shipping data.
        
        Args:
            n_samples (int): Number of samples to generate
            
        Returns:
            pd.DataFrame: Trade data
        """
        trade_data = []
        
        for i in range(n_samples):
            origin_port, origin_coords = random.choice(list(self.ports.items()))
            destination_port, dest_coords = random.choice(list(self.ports.items()))
            
            # Ensure different origin and destination
            while destination_port == origin_port:
                destination_port, dest_coords = random.choice(list(self.ports.items()))
            
            commodity = np.random.choice(self.commodities)
            
            # Generate realistic trade volumes (log-normal distribution)
            trade_volume = np.random.lognormal(mean=8, sigma=1.5)
            
            # Shipping distance affects risk
            distance = np.sqrt((origin_coords[0] - dest_coords[0]) ** 2 + (origin_coords[1] - dest_coords[1]) ** 2)
            
            # Generate BL number
            bl_number = f'BL{i:08d}'
            
            trade_data.append({
                'bl_number': bl_number,
                'origin_port': origin_port,
                'destination_port': destination_port,
                'latitude': origin_coords[0],
                'longitude': origin_coords[1],
                'dest_latitude': dest_coords[0],
                'dest_longitude': dest_coords[1],
                'commodity': commodity,
                'trade_volume': trade_volume,
                'shipping_distance': distance,
                'transit_days': max(1, int(distance * 0.5 + np.random.normal(0, 2))),
                'vessel_capacity': np.random.choice([1000, 2000, 5000, 10000, 20000], p=[0.1, 0.2, 0.3, 0.3, 0.1])
            })
        
        return pd.DataFrame(trade_data)
    
    def generate_disruption_outcomes(self, base_data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate disruption outcomes based on risk factors.
        
        Args:
            base_data (pd.DataFrame): Base data with risk factors
            
        Returns:
            pd.DataFrame: Data with disruption outcomes
        """
        data = base_data.copy()
        
        # Calculate composite risk score
        risk_components = []
        
        # Weather risk
        if 'weather_severity' in data.columns:
            weather_risk = data['weather_severity'] / 10.0
            risk_components.append(weather_risk * 0.25)
        
        # Political risk
        if 'political_stability' in data.columns:
            political_risk = 1 - (data['political_stability'] / 10.0)
            risk_components.append(political_risk * 0.30)
        
        # Supplier risk
        if 'supplier_reliability' in data.columns:
            supplier_risk = 1 - data['supplier_reliability']
            risk_components.append(supplier_risk * 0.20)
        
        # Distance risk
        if 'shipping_distance' in data.columns:
            distance_risk = np.minimum(data['shipping_distance'] / 100.0, 1.0)
            risk_components.append(distance_risk * 0.15)
        
        # Trade volume risk (very high or low volumes are riskier)
        if 'trade_volume' in data.columns:
            normalized_volume = (data['trade_volume'] - data['trade_volume'].mean()) / data['trade_volume'].std()
            volume_risk = np.abs(normalized_volume) / 3.0  # Normalize to roughly 0-1
            volume_risk = np.minimum(volume_risk, 1.0)
            risk_components.append(volume_risk * 0.10)
        
        # Combine risk components
        if risk_components:
            composite_risk = np.sum(risk_components, axis=0)
        else:
            composite_risk = np.random.uniform(0, 1, len(data))
        
        # Add some noise
        composite_risk += np.random.normal(0, 0.1, len(data))
        composite_risk = np.clip(composite_risk, 0, 1)
        
        # Generate binary disruption outcome based on risk
        disruption_probability = composite_risk
        disruption_occurred = np.random.binomial(1, disruption_probability)
        
        # Generate disruption severity (only for actual disruptions)
        disruption_severity = np.where(
            disruption_occurred,
            np.random.gamma(2, composite_risk * 5),  # Higher risk leads to more severe disruptions
            0
        )
        
        # Generate delay hours (for disruptions)
        delay_hours = np.where(
            disruption_occurred,
            np.random.exponential(scale=composite_risk * 48),  # 0-200+ hours possible
            0
        )
        
        # Generate financial impact
        impact_multiplier = data.get('trade_volume', 1000) / 1000.0  # Scale by trade volume
        financial_impact = disruption_severity * impact_multiplier * np.random.uniform(100, 10000)
        
        # Add outcomes to data
        data['risk_score'] = composite_risk
        data['disruption_risk'] = (composite_risk > 0.5).astype(int)  # Binary classification target
        data['disruption_occurred'] = disruption_occurred
        data['disruption_severity'] = disruption_severity
        data['delay_hours'] = delay_hours
        data['financial_impact'] = financial_impact
        
        return data
    
    def generate_comprehensive_dataset(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate a comprehensive synthetic dataset combining all risk factors.
        
        Args:
            n_samples (int): Number of samples to generate
            
        Returns:
            pd.DataFrame: Comprehensive synthetic dataset
        """
        logger.info(f"Generating comprehensive dataset with {n_samples} samples...")
        
        # Generate timestamps
        start_date = datetime.now() - timedelta(days=365 * 2)  # 2 years of data
        dates = [start_date + timedelta(days=x) for x in range(730)]
        timestamps = [random.choice(dates) for _ in range(n_samples)]
        
        # Generate base components
        weather_data = self.generate_weather_data(n_samples)
        geo_data = self.generate_geopolitical_data(n_samples)
        supplier_data = self.generate_supplier_data(n_samples)
        trade_data = self.generate_trade_data(n_samples)
        
        # Combine all data
        combined_data = pd.concat([
            pd.DataFrame({'timestamp': timestamps}),
            weather_data,
            geo_data,
            supplier_data,
            trade_data
        ], axis=1)
        
        # Generate disruption outcomes
        final_data = self.generate_disruption_outcomes(combined_data)
        
        # Add some additional computed features
        final_data['hour'] = pd.to_datetime(final_data['timestamp']).dt.hour
        final_data['day_of_week'] = pd.to_datetime(final_data['timestamp']).dt.dayofweek
        final_data['month'] = pd.to_datetime(final_data['timestamp']).dt.month
        final_data['is_weekend'] = final_data['day_of_week'].isin([5, 6]).astype(int)
        
        logger.info(f"Generated dataset with {len(final_data)} samples and {len(final_data.columns)} features")
        
        return final_data
    
    def save_dataset(self, data: pd.DataFrame, filepath: str):
        """
        Save generated dataset to file.
        
        Args:
            data (pd.DataFrame): Dataset to save
            filepath (str): Path to save the data
        """
        data.to_csv(filepath, index=False)
        logger.info(f"Dataset saved to {filepath}")
    
    def generate_and_save(self, filepath: str, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate and save a comprehensive dataset.
        
        Args:
            filepath (str): Path to save the dataset
            n_samples (int): Number of samples to generate
            
        Returns:
            pd.DataFrame: Generated dataset
        """
        data = self.generate_comprehensive_dataset(n_samples)
        self.save_dataset(data, filepath)
        return data


def create_sample_datasets():
    """Create sample datasets for training and testing."""
    generator = SyntheticDataGenerator()
    
    # Generate training dataset
    train_data = generator.generate_and_save(
        'c:/hack/supply_chain_risk_prediction/data/train_data.csv',
        n_samples=5000
    )
    
    # Generate test dataset
    test_data = generator.generate_and_save(
        'c:/hack/supply_chain_risk_prediction/data/test_data.csv',
        n_samples=1000
    )
    
    # Generate validation dataset
    val_data = generator.generate_and_save(
        'c:/hack/supply_chain_risk_prediction/data/val_data.csv',
        n_samples=500
    )
    
    logger.info("Sample datasets created successfully!")
    
    return train_data, test_data, val_data


if __name__ == "__main__":
    # Generate sample datasets
    train_data, test_data, val_data = create_sample_datasets()
    
    # Display basic statistics
    print("\nDataset Statistics:")
    print(f"Training data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    print(f"Validation data shape: {val_data.shape}")
    
    print(f"\nDisruption rate in training data: {train_data['disruption_occurred'].mean():.2%}")
    print(f"Average risk score: {train_data['risk_score'].mean():.3f}")
    print(f"Average delay hours (when disrupted): {train_data[train_data['disruption_occurred'] == 1]['delay_hours'].mean():.1f}")