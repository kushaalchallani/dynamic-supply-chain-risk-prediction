import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import DataIngestionConfig
from supply_chain_risk_prediction.utils.common import create_directories

# Add data directory to path to import enhanced generator
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root / "data"))

try:
    from enhanced_synthetic_data import EnhancedSyntheticDataGenerator
    from real_dataset_loader import RealDatasetLoader, load_real_dataset
except ImportError:
    logger.warning("Enhanced/Real data generators not found, using basic generator")
    EnhancedSyntheticDataGenerator = None
    RealDatasetLoader = None


class DataIngestion:
    """Data ingestion component for supply chain risk prediction"""
    
    def __init__(self, config: DataIngestionConfig):
        self.config = config
    
    def download_file(self):
        """Generate enhanced synthetic supply chain data or load real dataset"""
        try:
            logger.info("=== DATA SOURCE SELECTION ===")
            
            # Check for real dataset file first
            real_data_path = self.config.root_dir.parent / "data" / "real_supply_chain_data.csv"
            
            if real_data_path.exists():
                logger.info("🔥 REAL DATASET FOUND! Using actual supply chain data...")
                df = pd.read_csv(real_data_path)
                
                # Validate and clean real data
                df = self._process_real_dataset(df)
                
                logger.info(f"✅ Loaded REAL dataset with {len(df)} samples and {len(df.columns)} features")
                
            elif RealDatasetLoader is not None:
                logger.info("📊 Using realistic synthetic data based on industry patterns...")
                loader = RealDatasetLoader()
                df = loader.load_supply_chain_incidents_dataset()
                logger.info(f"✅ Generated realistic dataset with {len(df)} samples and {len(df.columns)} features")
                
            elif EnhancedSyntheticDataGenerator is not None:
                # Use enhanced data generator
                logger.info("🚀 Using enhanced synthetic data generator with realistic correlations...")
                generator = EnhancedSyntheticDataGenerator(seed=42)
                df = generator.generate_realistic_dataset(n_samples=2000, add_features=True)
                logger.info(f"✅ Generated enhanced dataset with {len(df)} samples and {len(df.columns)} features")
                
            else:
                # Fallback to improved basic synthetic data
                logger.info("⚡ Using improved basic synthetic data generator...")
                df = self._generate_improved_basic_data()
                logger.info(f"✅ Generated basic enhanced dataset with {len(df)} samples")
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(self.config.local_data_file), exist_ok=True)
            
            # Save the data
            df.to_csv(self.config.local_data_file, index=False)
            logger.info(f"📁 Data saved to {self.config.local_data_file}")
            logger.info(f"📈 Dataset statistics - Risk Score Mean: {df['risk_score'].mean():.1f}, Std: {df['risk_score'].std():.1f}")
            
        except Exception as e:
            logger.error(f"❌ Error in data generation: {str(e)}")
            raise e
    
    def _process_real_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process and validate real dataset"""
        try:
            logger.info("🔧 Processing real dataset...")
            
            # Standard column mappings for real datasets
            column_mappings = {
                'supplier': 'supplier_name',
                'vendor': 'supplier_name', 
                'company': 'supplier_name',
                'location': 'country',
                'region': 'country',
                'tier': 'supplier_tier',
                'level': 'supplier_tier',
                'financial_rating': 'financial_health_score',
                'credit_score': 'financial_health_score',
                'delivery_rating': 'delivery_performance',
                'on_time_delivery': 'delivery_performance',
                'quality_rating': 'quality_score',
                'political_risk': 'geopolitical_risk',
                'country_risk': 'geopolitical_risk',
                'lead_time': 'lead_time_days'
            }
            
            # Apply column mappings
            for old_col, new_col in column_mappings.items():
                if old_col in df.columns and new_col not in df.columns:
                    df[new_col] = df[old_col]
                    logger.info(f"📝 Mapped '{old_col}' → '{new_col}'")
            
            # Ensure required columns exist
            required_columns = [
                'supplier_name', 'country', 'supplier_tier', 'financial_health_score',
                'delivery_performance', 'quality_score', 'price_volatility', 
                'geopolitical_risk', 'weather_impact_score', 'lead_time_days',
                'inventory_turnover', 'risk_score'
            ]
            
            # Generate missing columns with realistic values
            for col in required_columns:
                if col not in df.columns:
                    if col == 'supplier_name':
                        df[col] = df.index.map(lambda x: f'Supplier_{x:04d}')
                    elif col == 'country':
                        df[col] = np.random.choice(['China', 'USA', 'Germany', 'India', 'Japan'], len(df))
                    elif col == 'supplier_tier':
                        df[col] = np.random.choice(['Tier_1', 'Tier_2', 'Tier_3'], len(df))
                    elif col in ['financial_health_score', 'delivery_performance', 'quality_score']:
                        df[col] = np.random.uniform(50, 95, len(df))
                    elif col in ['price_volatility', 'geopolitical_risk', 'weather_impact_score']:
                        df[col] = np.random.uniform(0, 8, len(df))
                    elif col == 'lead_time_days':
                        df[col] = np.random.randint(5, 90, len(df))
                    elif col == 'inventory_turnover':
                        df[col] = np.random.uniform(2, 15, len(df))
                    elif col == 'risk_score':
                        # Calculate risk score if not provided
                        df[col] = self._calculate_risk_score(df)
                    
                    logger.info(f"➕ Generated missing column: {col}")
            
            # Clean and validate data
            df = self._clean_dataset(df)
            
            logger.info(f"✅ Real dataset processed successfully!")
            return df
            
        except Exception as e:
            logger.error(f"❌ Error processing real dataset: {str(e)}")
            raise e
    
    def _calculate_risk_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate risk score from available features"""
        try:
            # Country risk mapping
            country_risk = df['country'].map({
                'China': 0.4, 'India': 0.5, 'Brazil': 0.5, 'Mexico': 0.4,
                'USA': 0.2, 'Germany': 0.15, 'Japan': 0.2, 'UK': 0.2,
                'Vietnam': 0.45, 'Thailand': 0.4, 'Taiwan': 0.25
            }).fillna(0.3)  # Default risk
            
            # Tier risk mapping
            tier_risk = df['supplier_tier'].map({
                'Tier_1': 0.1, 'Tier_2': 0.2, 'Tier_3': 0.3
            }).fillna(0.2)
            
            # Calculate composite risk score
            risk_score = (
                country_risk * 25 +  # Country risk (25%)
                (100 - df['financial_health_score']) * 0.2 +  # Financial risk (20%)
                (100 - df['delivery_performance']) * 0.15 +  # Delivery risk (15%)
                (100 - df['quality_score']) * 0.15 +  # Quality risk (15%)
                df.get('geopolitical_risk', 3) * 2 +  # Geopolitical (8%)
                df.get('price_volatility', 2) * 1.5 +  # Price volatility (6%)
                df.get('weather_impact_score', 2) * 1 +  # Weather (4%)
                tier_risk * 20 +  # Tier risk (7%)
                np.random.normal(0, 2, len(df))  # Noise
            )
            
            # Clip to valid range
            return np.clip(risk_score, 5, 95)
            
        except Exception as e:
            logger.warning(f"Could not calculate risk score: {str(e)}")
            return pd.Series(np.random.uniform(10, 80, len(df)))
    
    def _clean_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate dataset"""
        try:
            # Handle missing values
            df = df.fillna({
                'financial_health_score': df['financial_health_score'].median(),
                'delivery_performance': df['delivery_performance'].median(),
                'quality_score': df['quality_score'].median(),
                'price_volatility': df['price_volatility'].median(),
                'geopolitical_risk': df['geopolitical_risk'].median(),
                'weather_impact_score': df['weather_impact_score'].median(),
                'lead_time_days': df['lead_time_days'].median(),
                'inventory_turnover': df['inventory_turnover'].median()
            })
            
            # Validate ranges
            df['financial_health_score'] = df['financial_health_score'].clip(0, 100)
            df['delivery_performance'] = df['delivery_performance'].clip(0, 100)
            df['quality_score'] = df['quality_score'].clip(0, 100)
            df['price_volatility'] = df['price_volatility'].clip(0, 20)
            df['geopolitical_risk'] = df['geopolitical_risk'].clip(0, 10)
            df['weather_impact_score'] = df['weather_impact_score'].clip(0, 10)
            df['lead_time_days'] = df['lead_time_days'].clip(1, 365)
            df['inventory_turnover'] = df['inventory_turnover'].clip(0.1, 50)
            df['risk_score'] = df['risk_score'].clip(5, 95)
            
            # Remove duplicates
            initial_len = len(df)
            df = df.drop_duplicates()
            if len(df) < initial_len:
                logger.info(f"🧹 Removed {initial_len - len(df)} duplicate records")
            
            return df
            
        except Exception as e:
            logger.error(f"Error cleaning dataset: {str(e)}")
            return df
    
    def _generate_improved_basic_data(self) -> pd.DataFrame:
        """Generate improved basic synthetic data as fallback"""
        try:
            logger.info("Creating enhanced synthetic supply chain data...")
            
            if EnhancedSyntheticDataGenerator is not None:
                # Use enhanced data generator
                logger.info("Using enhanced synthetic data generator with realistic correlations...")
                generator = EnhancedSyntheticDataGenerator(seed=42)
                df = generator.generate_realistic_dataset(n_samples=2000, add_features=True)
                logger.info(f"Generated enhanced dataset with {len(df)} samples and {len(df.columns)} features")
            else:
                # Fallback to basic synthetic data generation
                logger.info("Using basic synthetic data generator...")
                np.random.seed(42)
                n_samples = 1000
                
                # Enhanced basic generation with better correlations
                countries = ['China', 'USA', 'Germany', 'India', 'Japan', 'Brazil', 'Mexico']
                tiers = ['Tier_1', 'Tier_2', 'Tier_3']
                
                data = []
                for i in range(n_samples):
                    # Country selection with realistic probabilities
                    country = np.random.choice(countries, p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.05, 0.05])
                    tier = np.random.choice(tiers, p=[0.3, 0.5, 0.2])
                    
                    # Base risk by country
                    country_risk = {
                        'China': 0.4, 'India': 0.5, 'Brazil': 0.5, 'Mexico': 0.4,
                        'USA': 0.2, 'Germany': 0.15, 'Japan': 0.2
                    }[country]
                    
                    # Tier-based performance
                    tier_multiplier = {'Tier_1': 1.2, 'Tier_2': 1.0, 'Tier_3': 0.8}[tier]
                    
                    # Correlated features
                    base_performance = 75 + np.random.normal(0, 10)
                    financial_health = max(20, min(100, base_performance * tier_multiplier + np.random.normal(0, 5)))
                    delivery_performance = max(50, min(100, base_performance * tier_multiplier + np.random.normal(0, 8)))
                    quality_score = max(40, min(100, base_performance * tier_multiplier + np.random.normal(0, 6)))
                    
                    # Risk factors
                    geopolitical_risk = country_risk * 10 + np.random.normal(0, 1)
                    price_volatility = max(0.1, country_risk * 5 + np.random.exponential(1))
                    weather_impact = max(0, country_risk * 8 + np.random.normal(0, 2))
                    
                    # Lead time and inventory
                    lead_time = max(5, 45 - tier_multiplier * 10 + np.random.normal(0, 8))
                    inventory_turnover = max(1, tier_multiplier * 6 + np.random.normal(0, 1.5))
                    
                    # Calculate risk score with realistic formula
                    risk_score = (
                        country_risk * 30 +
                        (100 - financial_health) * 0.25 +
                        (100 - delivery_performance) * 0.2 +
                        (100 - quality_score) * 0.15 +
                        geopolitical_risk * 0.5 +
                        price_volatility * 0.3 +
                        weather_impact * 0.2 +
                        np.random.normal(0, 3)  # noise
                    )
                    risk_score = max(5, min(95, risk_score))
                    
                    data.append({
                        'supplier_id': i + 1,
                        'supplier_name': f'Supplier_{i}',
                        'country': country,
                        'supplier_tier': tier,
                        'financial_health_score': round(financial_health, 1),
                        'delivery_performance': round(delivery_performance, 1),
                        'quality_score': round(quality_score, 1),
                        'price_volatility': round(price_volatility, 1),
                        'geopolitical_risk': round(geopolitical_risk, 1),
                        'weather_impact_score': round(weather_impact, 1),
                        'lead_time_days': int(lead_time),
                        'inventory_turnover': round(inventory_turnover, 1),
                        'risk_score': round(risk_score, 1)
                    })
                
                df = pd.DataFrame(data)
                logger.info(f"Generated basic enhanced dataset with {len(df)} samples")
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(self.config.local_data_file), exist_ok=True)
            
            # Save the data
            df.to_csv(self.config.local_data_file, index=False)
            logger.info(f"Enhanced synthetic data saved to {self.config.local_data_file}")
            logger.info(f"Dataset statistics - Risk Score Mean: {df['risk_score'].mean():.1f}, Std: {df['risk_score'].std():.1f}")
            
        except Exception as e:
            logger.error(f"Error in enhanced data generation: {str(e)}")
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
