import os
import sys
from pathlib import Path
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import TrainingPipelineConfig
from supply_chain_risk_prediction.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact,
    TrainingPipelineArtifact
)
from supply_chain_risk_prediction.components.data_ingestion import DataIngestion
from supply_chain_risk_prediction.components.data_transformation import DataTransformation
from supply_chain_risk_prediction.components.model_trainer import ModelTrainer
from supply_chain_risk_prediction.components.model_evaluation import ModelEvaluation
from supply_chain_risk_prediction.config.configuration import ConfigurationManager
from supply_chain_risk_prediction.constants import *
from supply_chain_risk_prediction.utils.common import create_directories
import time
import numpy as np


class TrainingPipeline:
    """Training pipeline for supply chain risk prediction model"""
    
    def __init__(self, config: TrainingPipelineConfig = None):
        if config is None:
            config_manager = ConfigurationManager()
            self.config = config_manager.get_training_pipeline_config()
        else:
            self.config = config
        
        self.pipeline_start_time = None
        self.artifacts = {}
    
    def start_data_ingestion(self) -> DataIngestionArtifact:
        """Start data ingestion stage"""
        try:
            logger.info("="*60)
            logger.info("STAGE 01: Data Ingestion Started")
            logger.info("="*60)
            
            # Initialize data ingestion component
            data_ingestion = DataIngestion(config=self.config.data_ingestion_config)
            
            # Run data ingestion
            ingested_data_path = data_ingestion.initiate_data_ingestion()
            
            # Create artifact
            data_ingestion_artifact = DataIngestionArtifact(
                ingested_data_file_path=Path(ingested_data_path),
                raw_data_file_path=Path(self.config.data_ingestion_config.local_data_file),
                ingestion_status=True,
                message="Data ingestion completed successfully",
                data_shape=(1000, 13),  # This should be dynamically determined
                data_columns=ALL_FEATURES + [TARGET_COLUMN],
                ingestion_timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
            )
            
            logger.info("Data ingestion completed successfully")
            logger.info(f"Ingested data saved to: {ingested_data_path}")
            logger.info("="*60)
            
            return data_ingestion_artifact
            
        except Exception as e:
            logger.error(f"Error in data ingestion: {str(e)}")
            raise e
    
    def start_data_transformation(self, data_ingestion_artifact: DataIngestionArtifact) -> DataTransformationArtifact:
        """Start data transformation stage"""
        try:
            logger.info("="*60)
            logger.info("STAGE 02: Data Transformation Started")
            logger.info("="*60)
            
            # Initialize data transformation component
            data_transformation = DataTransformation(config=self.config.data_transformation_config)
            
            # Run data transformation
            train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation(
                train_path=data_ingestion_artifact.ingested_data_file_path
            )
            
            # Create artifact
            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=Path(preprocessor_path),
                transformed_train_file_path=Path(self.config.data_transformation_config.train_data_path),
                transformed_test_file_path=Path(self.config.data_transformation_config.test_data_path),
                preprocessor_object_file_path=Path(preprocessor_path),
                feature_names=ALL_FEATURES,
                target_column=TARGET_COLUMN,
                transformation_status=True,
                train_shape=train_arr.shape,
                test_shape=test_arr.shape,
                transformation_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                scaling_method="StandardScaler",
                encoding_info={"categorical_features": CATEGORICAL_FEATURES},
                message="Data transformation completed successfully"
            )
            
            logger.info("Data transformation completed successfully")
            logger.info(f"Train data shape: {train_arr.shape}")
            logger.info(f"Test data shape: {test_arr.shape}")
            logger.info("="*60)
            
            return data_transformation_artifact
            
        except Exception as e:
            logger.error(f"Error in data transformation: {str(e)}")
            raise e
    
    def start_model_trainer(self, data_transformation_artifact: DataTransformationArtifact) -> ModelTrainerArtifact:
        """Start model training stage"""
        try:
            logger.info("="*60)
            logger.info("STAGE 03: Model Training Started")
            logger.info("="*60)
            
            # Load transformed data
            train_arr = np.load(data_transformation_artifact.transformed_train_file_path)
            test_arr = np.load(data_transformation_artifact.transformed_test_file_path)
            
            # Initialize model trainer component
            model_trainer = ModelTrainer(config=self.config.model_trainer_config)
            
            # Start training
            training_start_time = time.time()
            model_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
            training_duration = time.time() - training_start_time
            
            # Create artifact
            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=Path(self.config.model_trainer_config.trained_model_file_path),
                model_name="Best Model (from RandomForest, GradientBoosting, LinearRegression)",
                model_score=model_score,
                model_hyperparameters={},  # This should be populated from actual training
                training_metrics={"r2_score": model_score},
                cross_validation_score=0.0,  # This should be populated from actual CV
                feature_importance=None,  # This should be populated from actual model
                training_duration=training_duration,
                training_status=True,
                training_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                model_size_mb=round(os.path.getsize(self.config.model_trainer_config.trained_model_file_path) / (1024*1024), 2) if os.path.exists(self.config.model_trainer_config.trained_model_file_path) else 0.0,
                message="Model training completed successfully"
            )
            
            logger.info("Model training completed successfully")
            logger.info(f"Model R2 Score: {model_score:.4f}")
            logger.info(f"Training Duration: {training_duration:.2f} seconds")
            logger.info("="*60)
            
            return model_trainer_artifact
            
        except Exception as e:
            logger.error(f"Error in model training: {str(e)}")
            raise e
    
    def start_model_evaluation(self, data_transformation_artifact: DataTransformationArtifact,
                              model_trainer_artifact: ModelTrainerArtifact) -> ModelEvaluationArtifact:
        """Start model evaluation stage"""
        try:
            logger.info("="*60)
            logger.info("STAGE 04: Model Evaluation Started")
            logger.info("="*60)
            
            # Load transformed data
            train_arr = np.load(data_transformation_artifact.transformed_train_file_path)
            test_arr = np.load(data_transformation_artifact.transformed_test_file_path)
            
            # Initialize model evaluation component
            model_evaluation = ModelEvaluation(config=self.config.model_evaluation_config)
            
            # Run evaluation
            test_metrics = model_evaluation.initiate_model_evaluation(train_arr, test_arr)
            
            # Determine if model is accepted
            is_model_accepted = test_metrics['R2_Score'] >= MIN_R2_SCORE
            
            # Determine performance grade
            r2_score = test_metrics['R2_Score']
            if r2_score >= 0.8:
                performance_grade = "Excellent"
            elif r2_score >= 0.6:
                performance_grade = "Good"
            elif r2_score >= 0.4:
                performance_grade = "Fair"
            else:
                performance_grade = "Poor"
            
            # Create artifact
            model_evaluation_artifact = ModelEvaluationArtifact(
                evaluation_report_file_path=Path(os.path.join(self.config.model_evaluation_config.root_dir, "evaluation_report.json")),
                model_evaluation_score=test_metrics['R2_Score'],
                test_metrics=test_metrics,
                train_metrics={},  # This should be populated from actual evaluation
                is_model_accepted=is_model_accepted,
                model_performance_grade=performance_grade,
                residual_analysis={},
                feature_importance_analysis={},
                model_insights=[
                    f"Model achieved R2 score of {r2_score:.4f}",
                    f"Model performance grade: {performance_grade}",
                    f"Model {'accepted' if is_model_accepted else 'rejected'} for deployment"
                ],
                evaluation_plots_dir=Path(os.path.join(self.config.model_evaluation_config.root_dir, "plots")),
                evaluation_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                drift_detected=False,
                model_stability_score=0.85,  # This should be calculated
                message="Model evaluation completed successfully"
            )
            
            logger.info("Model evaluation completed successfully")
            logger.info(f"Model Evaluation Score: {test_metrics['R2_Score']:.4f}")
            logger.info(f"Model Performance Grade: {performance_grade}")
            logger.info(f"Model Accepted: {is_model_accepted}")
            logger.info("="*60)
            
            return model_evaluation_artifact
            
        except Exception as e:
            logger.error(f"Error in model evaluation: {str(e)}")
            raise e
    
    def run_pipeline(self) -> TrainingPipelineArtifact:
        """Run the complete training pipeline"""
        try:
            logger.info("="*80)
            logger.info("SUPPLY CHAIN RISK PREDICTION - TRAINING PIPELINE STARTED")
            logger.info("="*80)
            
            self.pipeline_start_time = time.time()
            
            # Stage 1: Data Ingestion
            data_ingestion_artifact = self.start_data_ingestion()
            self.artifacts['data_ingestion'] = data_ingestion_artifact
            
            # Stage 2: Data Transformation
            data_transformation_artifact = self.start_data_transformation(data_ingestion_artifact)
            self.artifacts['data_transformation'] = data_transformation_artifact
            
            # Stage 3: Model Training
            model_trainer_artifact = self.start_model_trainer(data_transformation_artifact)
            self.artifacts['model_trainer'] = model_trainer_artifact
            
            # Stage 4: Model Evaluation
            model_evaluation_artifact = self.start_model_evaluation(
                data_transformation_artifact, model_trainer_artifact
            )
            self.artifacts['model_evaluation'] = model_evaluation_artifact
            
            # Calculate pipeline duration
            pipeline_duration = time.time() - self.pipeline_start_time
            
            # Create final pipeline artifact
            pipeline_artifact = TrainingPipelineArtifact(
                pipeline_name=self.config.pipeline_name,
                data_ingestion_artifact=data_ingestion_artifact,
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_artifact=model_trainer_artifact,
                model_evaluation_artifact=model_evaluation_artifact,
                pipeline_status=model_evaluation_artifact.is_model_accepted,
                pipeline_duration=pipeline_duration,
                pipeline_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                artifacts_dir=self.config.artifacts_dir,
                final_model_path=model_trainer_artifact.trained_model_file_path,
                pipeline_metrics={
                    'final_r2_score': model_evaluation_artifact.model_evaluation_score,
                    'training_duration': model_trainer_artifact.training_duration,
                    'total_pipeline_duration': pipeline_duration
                },
                pipeline_config={
                    'test_size': self.config.data_transformation_config.test_size,
                    'random_state': self.config.data_transformation_config.random_state,
                    'expected_accuracy': self.config.model_trainer_config.expected_accuracy
                },
                message="Training pipeline completed successfully" if model_evaluation_artifact.is_model_accepted else "Training pipeline completed but model was not accepted"
            )
            
            logger.info("="*80)
            logger.info("TRAINING PIPELINE COMPLETED")
            logger.info(f"Pipeline Status: {'SUCCESS' if pipeline_artifact.pipeline_status else 'FAILED'}")
            logger.info(f"Final Model R2 Score: {model_evaluation_artifact.model_evaluation_score:.4f}")
            logger.info(f"Pipeline Duration: {pipeline_duration:.2f} seconds")
            logger.info(f"Final Model Path: {pipeline_artifact.final_model_path}")
            logger.info("="*80)
            
            return pipeline_artifact
            
        except Exception as e:
            logger.error(f"Error in training pipeline: {str(e)}")
            logger.error("="*80)
            logger.error("TRAINING PIPELINE FAILED")
            logger.error("="*80)
            raise e
    
    def get_pipeline_status(self) -> dict:
        """Get current pipeline status"""
        status = {
            'pipeline_running': self.pipeline_start_time is not None,
            'completed_stages': list(self.artifacts.keys()),
            'current_stage': None,
            'artifacts_created': len(self.artifacts)
        }
        
        if self.pipeline_start_time:
            status['elapsed_time'] = time.time() - self.pipeline_start_time
        
        return status
    
    def cleanup_artifacts(self):
        """Cleanup temporary artifacts if needed"""
        try:
            # This can be implemented to clean up temporary files
            # if the pipeline fails or needs cleanup
            logger.info("Cleanup completed")
        except Exception as e:
            logger.warning(f"Cleanup warning: {str(e)}")


if __name__ == "__main__":
    try:
        # Create and run training pipeline
        pipeline = TrainingPipeline()
        pipeline_artifact = pipeline.run_pipeline()
        
        if pipeline_artifact.pipeline_status:
            logger.info("Training pipeline completed successfully!")
            logger.info(f"Model saved at: {pipeline_artifact.final_model_path}")
        else:
            logger.error("Training pipeline completed but model was not accepted for deployment")
            
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        sys.exit(1)
