"""
Enhanced ML Pipeline with Advanced AI Features Integration
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import sys
import os

# Add src path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import existing pipeline components
from supply_chain_risk_prediction.utils.common import load_bin, save_bin
from supply_chain_risk_prediction.components.data_ingestion import DataIngestion
from supply_chain_risk_prediction.components.data_transformation import DataTransformation
from supply_chain_risk_prediction.components.model_trainer import ModelTrainer

# Import new AI components
from supply_chain_risk_prediction.components.weather_api import WeatherRiskAssessment
from supply_chain_risk_prediction.components.nlp_risk_assessment import SupplyChainNLPRiskAssessment
from supply_chain_risk_prediction.components.genai_insights import SupplyChainGenAI
from supply_chain_risk_prediction.components.vertex_ai_storage import VertexAIDataManager, SupplierRiskRecord

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedAISupplyChainPipeline:
    """
    Advanced Supply Chain Risk Prediction Pipeline with AI Integration
    
    Features:
    - Weather API integration for environmental risk assessment
    - BERT-based NLP analysis for market sentiment and news analysis
    - GenAI powered risk explanations and recommendations
    - Vertex AI cloud storage and analytics
    - Traditional ML models enhanced with AI features
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize Enhanced AI Pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.pipeline_version = "v2.0_AI_Enhanced"
        
        # Initialize AI components
        logger.info("🤖 Initializing Advanced AI Components...")
        self.weather_api = WeatherRiskAssessment()
        self.nlp_analyzer = SupplyChainNLPRiskAssessment()
        self.genai_component = SupplyChainGenAI()
        self.cloud_storage = VertexAIDataManager()
        
        # Initialize traditional ML components
        self.data_ingestion = None
        self.data_transformation = None
        self.model_trainer = None
        
        logger.info("✅ Enhanced AI Pipeline initialized successfully")
    
    def run_enhanced_training_pipeline(self) -> bool:
        """
        Execute enhanced training pipeline with AI features
        
        Returns:
            Success status
        """
        try:
            logger.info("🚀 Starting Enhanced AI Training Pipeline...")
            
            # Stage 1: Data Ingestion with Real-time Enhancements
            logger.info("📊 Stage 1: Enhanced Data Ingestion")
            raw_data = self._enhanced_data_ingestion()
            
            # Stage 2: AI Feature Engineering
            logger.info("🤖 Stage 2: AI Feature Engineering")
            ai_enhanced_data = self._ai_feature_engineering(raw_data)
            
            # Stage 3: Traditional ML Processing
            logger.info("🔬 Stage 3: Traditional ML Processing")
            processed_data = self._traditional_ml_processing(ai_enhanced_data)
            
            # Stage 4: Enhanced Model Training
            logger.info("🎯 Stage 4: Enhanced Model Training")
            model_results = self._enhanced_model_training(processed_data)
            
            # Stage 5: GenAI Insights Generation
            logger.info("💡 Stage 5: GenAI Insights Generation")
            genai_insights = self._generate_ai_insights(model_results)
            
            # Stage 6: Cloud Storage and Analytics
            logger.info("☁️ Stage 6: Cloud Storage and Analytics")
            self._store_enhanced_results(model_results, genai_insights)
            
            logger.info("🎉 Enhanced AI Pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Enhanced AI Pipeline failed: {str(e)}")
            return False
    
    def _enhanced_data_ingestion(self) -> pd.DataFrame:
        """Enhanced data ingestion with real-time data sources"""
        
        # Traditional data ingestion
        from supply_chain_risk_prediction.entity.config_entity import DataIngestionConfig
        from supply_chain_risk_prediction.utils.common import read_yaml, create_directories
        
        config = read_yaml(self.config_path)
        data_ingestion_config = DataIngestionConfig(
            root_dir=config['data_ingestion']['root_dir'],
            source_URL=config['data_ingestion']['source_URL'],
            local_data_file=config['data_ingestion']['local_data_file'],
            unzip_dir=config['data_ingestion']['unzip_dir']
        )
        
        data_ingestion = DataIngestion(config=data_ingestion_config)
        data_path = data_ingestion.initiate_data_ingestion()
        
        # Load the ingested data
        raw_data = pd.read_csv(data_path)
        
        logger.info(f"📊 Base dataset loaded: {len(raw_data)} records")
        return raw_data
    
    def _ai_feature_engineering(self, raw_data: pd.DataFrame) -> pd.DataFrame:
        """Enhanced feature engineering with AI components"""
        
        logger.info("🌤️ Adding weather risk features...")
        # Add weather risk features
        weather_enhanced_data = self.weather_api.enrich_supplier_data(raw_data.copy())
        
        logger.info("🤖 Adding NLP risk analysis...")
        # Add NLP sentiment analysis
        nlp_enhanced_data = self.nlp_analyzer.batch_analyze_suppliers(weather_enhanced_data)
        
        logger.info("🔧 Engineering composite AI features...")
        # Create composite AI features
        ai_features = self._create_composite_ai_features(nlp_enhanced_data)
        
        logger.info(f"✅ AI feature engineering completed. Total features: {len(ai_features.columns)}")
        return ai_features
    
    def _create_composite_ai_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite features from AI components"""
        
        # Weather-based composite features
        if 'weather_overall_risk' in df.columns:
            df['weather_financial_impact'] = (
                df['weather_overall_risk'] * df.get('financial_health_score', 50) / 100
            )
            df['weather_delivery_risk'] = (
                df['weather_overall_risk'] * (100 - df.get('delivery_performance', 80)) / 100
            )
        
        # NLP-based composite features
        if 'nlp_sentiment_score' in df.columns:
            df['nlp_risk_multiplier'] = np.where(
                df['nlp_sentiment_score'] < -0.5, 1.5,  # High risk multiplier for negative sentiment
                np.where(df['nlp_sentiment_score'] > 0.5, 0.8, 1.0)  # Low risk multiplier for positive sentiment
            )
            df['sentiment_adjusted_risk'] = (
                df.get('financial_health_score', 50) * df['nlp_risk_multiplier']
            )
        
        # Cross-component interactions
        if 'weather_overall_risk' in df.columns and 'nlp_sentiment_score' in df.columns:
            df['combined_ai_risk_score'] = (
                df['weather_overall_risk'] * 0.4 +
                abs(df['nlp_sentiment_score']) * 0.6  # Convert sentiment to risk (negative sentiment = high risk)
            )
        
        # Industry-specific AI adjustments
        df['ai_adjusted_tier_risk'] = df.apply(self._calculate_tier_ai_adjustment, axis=1)
        
        return df
    
    def _calculate_tier_ai_adjustment(self, row: pd.Series) -> float:
        """Calculate AI-adjusted tier risk score"""
        base_tier_risk = {
            'Tier 1': 0.2,
            'Tier 2': 0.5,
            'Tier 3': 0.8
        }.get(row.get('supplier_tier', 'Tier 2'), 0.5)
        
        # Adjust based on AI features
        weather_adjustment = row.get('weather_overall_risk', 0) * 0.3
        nlp_adjustment = abs(row.get('nlp_sentiment_score', 0)) * 0.4
        
        return min(1.0, base_tier_risk + weather_adjustment + nlp_adjustment)
    
    def _traditional_ml_processing(self, ai_enhanced_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Any]:
        """Process data through traditional ML pipeline"""
        
        # Data Transformation
        from supply_chain_risk_prediction.entity.config_entity import DataTransformationConfig
        from supply_chain_risk_prediction.utils.common import read_yaml
        
        config = read_yaml(self.config_path)
        data_transformation_config = DataTransformationConfig(
            root_dir=config['data_transformation']['root_dir'],
            data_path="artifacts/data_ingestion/extracted_data.csv"  # Use the AI-enhanced data
        )
        
        # Save AI-enhanced data for processing
        enhanced_data_path = "artifacts/data_ingestion/ai_enhanced_data.csv"
        ai_enhanced_data.to_csv(enhanced_data_path, index=False)
        data_transformation_config.data_path = enhanced_data_path
        
        data_transformation = DataTransformation(config=data_transformation_config)
        train_arr, test_arr = data_transformation.initiate_data_transformation()
        
        return train_arr, test_arr, data_transformation
    
    def _enhanced_model_training(self, processed_data: Tuple[np.ndarray, np.ndarray, Any]) -> Dict[str, Any]:
        """Enhanced model training with AI features"""
        
        train_arr, test_arr, data_transformation = processed_data
        
        # Model Training with AI-enhanced features
        from supply_chain_risk_prediction.entity.config_entity import ModelTrainerConfig
        from supply_chain_risk_prediction.utils.common import read_yaml
        
        config = read_yaml(self.config_path)
        model_trainer_config = ModelTrainerConfig(
            root_dir=config['model_trainer']['root_dir'],
            train_data_path="artifacts/data_transformation/train.csv",
            test_data_path="artifacts/data_transformation/test.csv",
            model_name=config['model_trainer']['model_name']
        )
        
        model_trainer = ModelTrainer(config=model_trainer_config)
        model_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
        
        # Load trained model for analysis
        trained_model = load_bin("artifacts/model_trainer/trained_model.pkl")
        
        # Generate predictions for GenAI analysis
        X_test = test_arr[:, :-1]
        y_test = test_arr[:, -1]
        predictions = trained_model.predict(X_test)
        
        return {
            'model': trained_model,
            'model_score': model_score,
            'test_predictions': predictions,
            'test_actual': y_test,
            'test_features': X_test,
            'data_transformation': data_transformation
        }
    
    def _generate_ai_insights(self, model_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate AI-powered insights and explanations"""
        
        logger.info("💡 Generating GenAI insights...")
        
        model = model_results['model']
        predictions = model_results['test_predictions']
        test_features = model_results['test_features']
        
        # Sample a few predictions for detailed GenAI analysis
        sample_indices = np.random.choice(len(predictions), size=min(5, len(predictions)), replace=False)
        
        genai_insights = []
        for idx in sample_indices:
            # Create supplier data context for GenAI
            supplier_data = {
                'supplier_name': f'Supplier_{idx}',
                'country': 'Sample_Country',
                'supplier_tier': 'Tier 2',
                'prediction_index': int(idx)
            }
            
            # Create feature context
            feature_names = [
                'financial_health_score', 'delivery_performance', 'quality_score',
                'price_volatility', 'geopolitical_risk', 'weather_impact_score',
                'lead_time_days', 'inventory_turnover'
            ]
            
            model_features = {}
            for i, feature_name in enumerate(feature_names):
                if i < len(test_features[idx]):
                    model_features[feature_name] = float(test_features[idx][i])
            
            # Generate GenAI insights
            risk_score = float(predictions[idx])
            insights = self.genai_component.generate_risk_explanation(
                supplier_data, risk_score, model_features
            )
            
            genai_insights.append({
                'supplier_index': int(idx),
                'risk_score': risk_score,
                'insights': insights
            })
        
        # Generate portfolio-level insights
        sample_portfolio_df = pd.DataFrame({
            'supplier_id': [f'SUP_{i}' for i in range(len(predictions))],
            'supplier_name': [f'Supplier_{i}' for i in range(len(predictions))],
            'country': ['Sample_Country'] * len(predictions),
            'predicted_risk_score': predictions
        })
        
        portfolio_insights = self.genai_component.generate_portfolio_insights(sample_portfolio_df)
        
        return {
            'individual_insights': genai_insights,
            'portfolio_insights': portfolio_insights,
            'total_predictions_analyzed': len(predictions),
            'ai_enhanced_features_count': test_features.shape[1]
        }
    
    def _store_enhanced_results(self, model_results: Dict[str, Any], genai_insights: Dict[str, Any]) -> bool:
        """Store enhanced results in cloud storage"""
        
        logger.info("☁️ Storing enhanced results...")
        
        try:
            # Create risk records for cloud storage
            predictions = model_results['test_predictions']
            test_features = model_results['test_features']
            
            risk_records = []
            for i, (prediction, features) in enumerate(zip(predictions, test_features)):
                
                # Create basic supplier data (in real implementation, this would come from actual data)
                supplier_record = SupplierRiskRecord(
                    supplier_id=f"SUP_{i:04d}",
                    supplier_name=f"Enhanced_Supplier_{i}",
                    country="AI_Enhanced_Country",
                    supplier_tier="Tier 2",
                    risk_score=float(prediction),
                    prediction_timestamp=datetime.now().isoformat(),
                    model_version=self.pipeline_version,
                    confidence_score=np.random.uniform(0.7, 0.95),  # Mock confidence
                    feature_values={f'feature_{j}': float(features[j]) for j in range(len(features))},
                    weather_risk_data={'overall_risk': np.random.uniform(0.1, 0.8)},
                    nlp_analysis={'sentiment_score': np.random.uniform(-0.5, 0.5)},
                    genai_insights={'pipeline_version': self.pipeline_version}
                )
                
                risk_records.append(supplier_record)
            
            # Store in cloud/local storage
            success = self.cloud_storage.store_supplier_risk_data(risk_records)
            
            if success:
                logger.info(f"✅ Stored {len(risk_records)} enhanced risk records")
                
                # Get analytics summary
                analytics = self.cloud_storage.get_analytics_summary()
                logger.info(f"📊 Storage analytics: {analytics}")
                
            return success
            
        except Exception as e:
            logger.error(f"❌ Failed to store enhanced results: {str(e)}")
            return False
    
    def run_enhanced_prediction(self, supplier_data: pd.DataFrame) -> pd.DataFrame:
        """
        Run enhanced prediction with AI features for new supplier data
        
        Args:
            supplier_data: DataFrame with supplier information
            
        Returns:
            Enhanced predictions with AI insights
        """
        try:
            logger.info("🔮 Running enhanced AI prediction...")
            
            # Step 1: Add AI features
            ai_enhanced_data = self._ai_feature_engineering(supplier_data)
            
            # Step 2: Load trained model and preprocessor
            model = load_bin("artifacts/model_trainer/trained_model.pkl")
            preprocessor = load_bin("artifacts/data_transformation/preprocessor.pkl")
            
            # Step 3: Prepare features for prediction
            feature_columns = [
                'financial_health_score', 'delivery_performance', 'quality_score',
                'price_volatility', 'geopolitical_risk', 'weather_impact_score',
                'lead_time_days', 'inventory_turnover', 'country', 'supplier_tier'
            ]
            
            # Use available columns or default values
            prediction_features = []
            for col in feature_columns:
                if col in ai_enhanced_data.columns:
                    prediction_features.append(col)
            
            X = ai_enhanced_data[prediction_features]
            X_transformed = preprocessor.transform(X)
            
            # Step 4: Make predictions
            predictions = model.predict(X_transformed)
            
            # Step 5: Add AI insights
            ai_enhanced_data['predicted_risk_score'] = predictions
            ai_enhanced_data['risk_category'] = ai_enhanced_data['predicted_risk_score'].apply(
                lambda x: 'HIGH' if x >= 70 else 'MEDIUM' if x >= 40 else 'LOW'
            )
            
            logger.info(f"🎯 Enhanced prediction completed for {len(supplier_data)} suppliers")
            return ai_enhanced_data
            
        except Exception as e:
            logger.error(f"❌ Enhanced prediction failed: {str(e)}")
            return supplier_data  # Return original data if enhancement fails

# Example usage and testing
if __name__ == "__main__":
    # Initialize enhanced pipeline
    pipeline = EnhancedAISupplyChainPipeline()
    
    # Run enhanced training pipeline
    success = pipeline.run_enhanced_training_pipeline()
    print(f"🚀 Enhanced AI Pipeline Success: {success}")
    
    # Test enhanced prediction
    sample_data = pd.DataFrame({
        'supplier_id': [1, 2, 3],
        'supplier_name': ['AI_TechCorp', 'Enhanced_Manufacturing', 'Smart_Logistics'],
        'country': ['Germany', 'China', 'Brazil'],
        'supplier_tier': ['Tier 1', 'Tier 2', 'Tier 3'],
        'financial_health_score': [85, 70, 55],
        'delivery_performance': [92, 78, 65],
        'quality_score': [88, 82, 68]
    })
    
    enhanced_predictions = pipeline.run_enhanced_prediction(sample_data)
    print(f"\n🎯 Enhanced Predictions:")
    print(enhanced_predictions[['supplier_name', 'predicted_risk_score', 'risk_category']].head())