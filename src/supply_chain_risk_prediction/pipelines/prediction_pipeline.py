import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import PredictionPipelineConfig
from supply_chain_risk_prediction.entity.artifact_entity import (
    RiskPredictionArtifact,
    PredictionPipelineArtifact
)
from supply_chain_risk_prediction.components.risk_predictor import RiskPredictor
from supply_chain_risk_prediction.config.configuration import ConfigurationManager
from supply_chain_risk_prediction.constants import *
from supply_chain_risk_prediction.utils.common import load_csv, save_csv, create_directories
import time


class PredictionPipeline:
    """Prediction pipeline for supply chain risk prediction"""
    
    def __init__(self, config: PredictionPipelineConfig = None):
        if config is None:
            config_manager = ConfigurationManager()
            self.config = config_manager.get_prediction_pipeline_config()
        else:
            self.config = config
        
        self.risk_predictor = None
        self.pipeline_start_time = None
    
    def initialize_predictor(self):
        """Initialize the risk predictor component"""
        try:
            logger.info("Initializing risk predictor...")
            
            # Create risk predictor config
            from supply_chain_risk_prediction.entity.config_entity import RiskPredictorConfig
            
            predictor_config = RiskPredictorConfig(
                root_dir=Path("artifacts/prediction"),
                model_path=self.config.model_path,
                preprocessor_path=self.config.preprocessor_path,
                feature_names=ALL_FEATURES,
                target_column=TARGET_COLUMN,
                confidence_threshold=self.config.confidence_threshold
            )
            
            self.risk_predictor = RiskPredictor(config=predictor_config)
            self.risk_predictor.load_model_and_preprocessor()
            
            logger.info("Risk predictor initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing predictor: {str(e)}")
            raise e
    
    def predict_single_supplier(self, supplier_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict risk for a single supplier"""
        try:
            if self.risk_predictor is None:
                self.initialize_predictor()
            
            logger.info(f"Predicting risk for supplier: {supplier_data.get('supplier_id', 'Unknown')}")
            
            # Get prediction with insights
            prediction_result = self.risk_predictor.predict_single(supplier_data)
            
            logger.info(f"Prediction completed. Risk Score: {prediction_result['risk_score']:.2f}, Category: {prediction_result['risk_category']}")
            
            return prediction_result
            
        except Exception as e:
            logger.error(f"Error in single supplier prediction: {str(e)}")
            raise e
    
    def predict_batch_suppliers(self, input_file_path: str, output_file_path: str = None) -> RiskPredictionArtifact:
        """Predict risk for batch of suppliers"""
        try:
            logger.info("="*60)
            logger.info("BATCH PREDICTION STARTED")
            logger.info("="*60)
            
            if self.risk_predictor is None:
                self.initialize_predictor()
            
            # Load input data
            logger.info(f"Loading data from: {input_file_path}")
            input_df = load_csv(Path(input_file_path))
            
            logger.info(f"Input data shape: {input_df.shape}")
            
            # Generate output path if not provided
            if output_file_path is None:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                output_file_path = os.path.join(self.config.prediction_output_dir, f"risk_predictions_{timestamp}.csv")
            
            # Make predictions
            predictions = self.risk_predictor.predict_risk_score(input_df)
            risk_categories = self.risk_predictor.predict_risk_category(predictions)
            
            # Calculate confidence scores (simplified version)
            confidence_scores = np.ones(len(predictions)) * 0.8  # Default confidence
            
            # Create results dataframe
            results_df = input_df.copy()
            results_df['predicted_risk_score'] = predictions
            results_df['predicted_risk_category'] = risk_categories
            results_df['confidence_score'] = confidence_scores
            
            # Add key risk factors and recommendations
            key_risk_factors = []
            recommendations = []
            
            for idx, row in input_df.iterrows():
                supplier_insights = self.risk_predictor.get_risk_insights(row.to_dict(), predictions[idx])
                key_risk_factors.append(', '.join(supplier_insights['key_risk_factors']) if supplier_insights['key_risk_factors'] else 'None')
                recommendations.append('; '.join(supplier_insights['recommendations']) if supplier_insights['recommendations'] else 'Continue monitoring')
            
            results_df['key_risk_factors'] = key_risk_factors
            results_df['recommendations'] = recommendations
            
            # Save results
            create_directories([os.path.dirname(output_file_path)])
            save_csv(results_df, Path(output_file_path))
            
            # Create prediction insights
            high_risk_suppliers = []
            for idx, row in results_df.iterrows():
                if row['predicted_risk_category'] == 'High':
                    high_risk_suppliers.append({
                        'supplier_id': row.get('supplier_id', f'supplier_{idx}'),
                        'supplier_name': row.get('supplier_name', f'Supplier {idx}'),
                        'risk_score': float(row['predicted_risk_score']),
                        'key_risk_factors': row['key_risk_factors'],
                        'recommendations': row['recommendations']
                    })
            
            # Create prediction summary
            prediction_summary = {
                'total_suppliers': len(results_df),
                'high_risk_count': len(results_df[results_df['predicted_risk_category'] == 'High']),
                'medium_risk_count': len(results_df[results_df['predicted_risk_category'] == 'Medium']),
                'low_risk_count': len(results_df[results_df['predicted_risk_category'] == 'Low']),
                'average_risk_score': float(np.mean(predictions)),
                'high_risk_percentage': float((len(results_df[results_df['predicted_risk_category'] == 'High']) / len(results_df)) * 100)
            }
            
            # Create artifact
            prediction_artifact = RiskPredictionArtifact(
                prediction_file_path=Path(output_file_path),
                predictions=predictions,
                prediction_probabilities=None,
                risk_categories=risk_categories,
                confidence_scores=confidence_scores,
                prediction_insights=[
                    f"Total suppliers analyzed: {prediction_summary['total_suppliers']}",
                    f"High risk suppliers: {prediction_summary['high_risk_count']} ({prediction_summary['high_risk_percentage']:.1f}%)",
                    f"Average risk score: {prediction_summary['average_risk_score']:.2f}",
                    f"Top risk factors identified across suppliers"
                ],
                high_risk_suppliers=high_risk_suppliers,
                prediction_summary=prediction_summary,
                prediction_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                prediction_status=True,
                input_data_shape=input_df.shape,
                message="Batch prediction completed successfully"
            )
            
            logger.info("="*60)
            logger.info("BATCH PREDICTION COMPLETED")
            logger.info(f"Total suppliers: {prediction_summary['total_suppliers']}")
            logger.info(f"High risk: {prediction_summary['high_risk_count']} ({prediction_summary['high_risk_percentage']:.1f}%)")
            logger.info(f"Medium risk: {prediction_summary['medium_risk_count']}")
            logger.info(f"Low risk: {prediction_summary['low_risk_count']}")
            logger.info(f"Results saved to: {output_file_path}")
            logger.info("="*60)
            
            return prediction_artifact
            
        except Exception as e:
            logger.error(f"Error in batch prediction: {str(e)}")
            raise e
    
    def run_prediction_pipeline(self, input_file_path: str, output_file_path: str = None) -> PredictionPipelineArtifact:
        """Run the complete prediction pipeline"""
        try:
            logger.info("="*80)
            logger.info("SUPPLY CHAIN RISK PREDICTION - PREDICTION PIPELINE STARTED")
            logger.info("="*80)
            
            self.pipeline_start_time = time.time()
            
            # Run batch prediction
            risk_prediction_artifact = self.predict_batch_suppliers(input_file_path, output_file_path)
            
            # Calculate pipeline duration
            pipeline_duration = time.time() - self.pipeline_start_time
            
            # Create pipeline artifact
            pipeline_artifact = PredictionPipelineArtifact(
                pipeline_name=self.config.pipeline_name,
                risk_prediction_artifact=risk_prediction_artifact,
                batch_prediction_status=risk_prediction_artifact.prediction_status,
                processed_records_count=risk_prediction_artifact.prediction_summary['total_suppliers'],
                failed_records_count=0,  # This should be tracked during actual prediction
                pipeline_duration=pipeline_duration,
                pipeline_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                output_file_path=risk_prediction_artifact.prediction_file_path,
                prediction_summary_report=risk_prediction_artifact.prediction_summary,
                error_log=[],
                message="Prediction pipeline completed successfully"
            )
            
            logger.info("="*80)
            logger.info("PREDICTION PIPELINE COMPLETED")
            logger.info(f"Pipeline Status: {'SUCCESS' if pipeline_artifact.batch_prediction_status else 'FAILED'}")
            logger.info(f"Processed Records: {pipeline_artifact.processed_records_count}")
            logger.info(f"Pipeline Duration: {pipeline_duration:.2f} seconds")
            logger.info(f"Output File: {pipeline_artifact.output_file_path}")
            logger.info("="*80)
            
            return pipeline_artifact
            
        except Exception as e:
            logger.error(f"Error in prediction pipeline: {str(e)}")
            logger.error("="*80)
            logger.error("PREDICTION PIPELINE FAILED")
            logger.error("="*80)
            raise e
    
    def get_pipeline_status(self) -> dict:
        """Get current pipeline status"""
        status = {
            'pipeline_running': self.pipeline_start_time is not None,
            'predictor_initialized': self.risk_predictor is not None,
            'model_loaded': self.risk_predictor.model is not None if self.risk_predictor else False
        }
        
        if self.pipeline_start_time:
            status['elapsed_time'] = time.time() - self.pipeline_start_time
        
        return status


class CustomDataPredictor:
    """Predictor for custom data formats and API usage"""
    
    def __init__(self):
        self.prediction_pipeline = PredictionPipeline()
    
    def predict_from_dict(self, supplier_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict from dictionary data"""
        try:
            return self.prediction_pipeline.predict_single_supplier(supplier_data)
        except Exception as e:
            logger.error(f"Error in dict prediction: {str(e)}")
            raise e
    
    def predict_from_json(self, json_data: str) -> Dict[str, Any]:
        """Predict from JSON string"""
        try:
            import json
            supplier_data = json.loads(json_data)
            return self.prediction_pipeline.predict_single_supplier(supplier_data)
        except Exception as e:
            logger.error(f"Error in JSON prediction: {str(e)}")
            raise e
    
    def validate_input_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate input data format"""
        validation_result = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'missing_features': []
        }
        
        try:
            # Check for required features
            missing_features = set(ALL_FEATURES) - set(data.keys())
            if missing_features:
                validation_result['missing_features'] = list(missing_features)
                validation_result['warnings'].append(f"Missing features: {missing_features}")
            
            # Validate data types for numerical features
            for feature in NUMERICAL_FEATURES:
                if feature in data:
                    try:
                        float(data[feature])
                    except (ValueError, TypeError):
                        validation_result['errors'].append(f"Invalid data type for {feature}: {data[feature]}")
                        validation_result['valid'] = False
            
            # Validate categorical features
            for feature in CATEGORICAL_FEATURES:
                if feature in data:
                    if not isinstance(data[feature], str):
                        validation_result['warnings'].append(f"Categorical feature {feature} should be string: {data[feature]}")
            
            logger.info(f"Data validation completed. Valid: {validation_result['valid']}")
            
        except Exception as e:
            validation_result['errors'].append(f"Validation error: {str(e)}")
            validation_result['valid'] = False
        
        return validation_result


if __name__ == "__main__":
    try:
        # Example usage
        pipeline = PredictionPipeline()
        
        # Example single prediction
        sample_data = {
            'supplier_id': 'SUP_0001',
            'supplier_name': 'Test Supplier',
            'country': 'USA',
            'supplier_tier': 'Tier_1',
            'financial_health_score': 75.0,
            'delivery_performance': 85.0,
            'quality_score': 80.0,
            'price_volatility': 2.0,
            'geopolitical_risk': 3.0,
            'weather_impact_score': 2.0,
            'lead_time_days': 25.0,
            'inventory_turnover': 8.0
        }
        
        result = pipeline.predict_single_supplier(sample_data)
        logger.info(f"Single prediction result: {result}")
        
    except Exception as e:
        logger.error(f"Prediction pipeline test failed: {str(e)}")
        sys.exit(1)
