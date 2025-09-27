import os
from pathlib import Path
from supply_chain_risk_prediction.constants import *
from supply_chain_risk_prediction.utils.common import read_yaml, create_directories
from supply_chain_risk_prediction.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
    RiskPredictorConfig,
    TrainingPipelineConfig,
    PredictionPipelineConfig,
    WebAppConfig,
    LoggingConfig,
    FeatureEngineeringConfig,
    ValidationConfig,
    ModelConfig
)


class ConfigurationManager:
    """Configuration manager class to handle all configurations"""
    
    def __init__(self,
                 config_filepath=CONFIG_FILE_PATH,
                 params_filepath=PARAMS_FILE_PATH,
                 schema_filepath=None):
        
        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        self.schema = read_yaml(schema_filepath) if schema_filepath else {}
        
        create_directories([self.config.artifacts_root])
    
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        """Get data ingestion configuration"""
        config = self.config.data_ingestion
        
        create_directories([config.root_dir])
        
        data_ingestion_config = DataIngestionConfig(
            root_dir=Path(config.root_dir),
            source_URL=config.source_URL,
            local_data_file=Path(config.local_data_file),
            unzip_dir=Path(config.unzip_dir)
        )
        
        return data_ingestion_config
    
    def get_data_transformation_config(self) -> DataTransformationConfig:
        """Get data transformation configuration"""
        config = self.config.data_transformation
        
        create_directories([config.root_dir])
        
        data_transformation_config = DataTransformationConfig(
            root_dir=Path(config.root_dir),
            data_path=Path(config.data_path),
            preprocessor_obj_file_path=Path(config.preprocessor_obj_file_path),
            train_data_path=Path(config.train_data_path),
            test_data_path=Path(config.test_data_path),
            test_size=config.test_size,
            random_state=config.random_state
        )
        
        return data_transformation_config
    
    def get_model_trainer_config(self) -> ModelTrainerConfig:
        """Get model trainer configuration"""
        config = self.config.model_trainer
        params = self.params.ModelTrainer
        
        create_directories([config.root_dir])
        
        model_trainer_config = ModelTrainerConfig(
            root_dir=Path(config.root_dir),
            train_data_path=Path(config.train_data_path),
            test_data_path=Path(config.test_data_path),
            model_name=config.model_name,
            target_column=TARGET_COLUMN,
            expected_accuracy=0.6,  # Default minimum accuracy threshold
            trained_model_file_path=Path(config.trained_model_file_path)
        )
        
        return model_trainer_config
    
    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        """Get model evaluation configuration"""
        config = self.config.model_evaluation
        params = self.params.ModelEvaluation
        
        create_directories([config.root_dir])
        
        model_evaluation_config = ModelEvaluationConfig(
            root_dir=Path(config.root_dir),
            test_data_path=Path(config.test_data_path),
            model_path=Path(config.model_path),
            all_params=params,
            metric_file_name=Path(config.metric_file_name),
            target_column=self.params.target_column,
            mlflow_uri=config.mlflow_uri
        )
        
        return model_evaluation_config
    
    def get_risk_predictor_config(self) -> RiskPredictorConfig:
        """Get risk predictor configuration"""
        config = self.config.risk_predictor
        
        create_directories([config.root_dir])
        
        risk_predictor_config = RiskPredictorConfig(
            root_dir=Path(config.root_dir),
            model_path=Path(config.model_path),
            preprocessor_path=Path(config.preprocessor_path),
            feature_names=config.feature_names,
            target_column=config.target_column,
            confidence_threshold=config.confidence_threshold
        )
        
        return risk_predictor_config
    
    def get_training_pipeline_config(self) -> TrainingPipelineConfig:
        """Get training pipeline configuration"""
        training_pipeline_config = TrainingPipelineConfig(
            pipeline_name="supply_chain_risk_training_pipeline",
            artifacts_dir=Path(self.config.artifacts_root),
            data_ingestion_config=self.get_data_ingestion_config(),
            data_transformation_config=self.get_data_transformation_config(),
            model_trainer_config=self.get_model_trainer_config(),
            model_evaluation_config=self.get_model_evaluation_config()
        )
        
        return training_pipeline_config
    
    def get_prediction_pipeline_config(self) -> PredictionPipelineConfig:
        """Get prediction pipeline configuration"""
        config = self.config.prediction_pipeline
        
        create_directories([config.prediction_output_dir])
        
        prediction_pipeline_config = PredictionPipelineConfig(
            pipeline_name="supply_chain_risk_prediction_pipeline",
            model_path=Path(config.model_path),
            preprocessor_path=Path(config.preprocessor_path),
            prediction_output_dir=Path(config.prediction_output_dir),
            batch_size=config.batch_size,
            confidence_threshold=config.confidence_threshold
        )
        
        return prediction_pipeline_config
    
    def get_webapp_config(self) -> WebAppConfig:
        """Get web application configuration"""
        config = self.config.webapp
        
        create_directories([config.upload_dir])
        
        webapp_config = WebAppConfig(
            app_host=config.app_host,
            app_port=config.app_port,
            debug_mode=config.debug_mode,
            template_dir=Path(config.template_dir),
            static_dir=Path(config.static_dir),
            upload_dir=Path(config.upload_dir),
            max_file_size=config.max_file_size,
            allowed_extensions=config.allowed_extensions
        )
        
        return webapp_config
    
    def get_logging_config(self) -> LoggingConfig:
        """Get logging configuration"""
        config = self.config.logging
        
        create_directories([config.log_dir])
        
        logging_config = LoggingConfig(
            log_dir=Path(config.log_dir),
            log_file=config.log_file,
            log_level=config.log_level,
            log_format=config.log_format,
            max_file_size=config.max_file_size,
            backup_count=config.backup_count
        )
        
        return logging_config
    
    def get_feature_engineering_config(self) -> FeatureEngineeringConfig:
        """Get feature engineering configuration"""
        config = self.config.feature_engineering
        
        feature_engineering_config = FeatureEngineeringConfig(
            numerical_features=config.numerical_features,
            categorical_features=config.categorical_features,
            scaling_method=config.scaling_method,
            encoding_method=config.encoding_method,
            feature_selection=config.feature_selection,
            feature_selection_method=config.feature_selection_method,
            n_features_to_select=config.get('n_features_to_select', None)
        )
        
        return feature_engineering_config
    
    def get_validation_config(self) -> ValidationConfig:
        """Get validation configuration"""
        config = self.config.validation
        
        validation_config = ValidationConfig(
            validate_schema=config.validate_schema,
            schema_file_path=Path(config.schema_file_path),
            data_quality_threshold=config.data_quality_threshold,
            missing_value_threshold=config.missing_value_threshold,
            outlier_detection_method=config.outlier_detection_method,
            outlier_threshold=config.outlier_threshold
        )
        
        return validation_config
    
    def get_model_config(self) -> ModelConfig:
        """Get model specific configuration"""
        config = self.config.model
        params = self.params.get('Model', {})
        
        model_config = ModelConfig(
            model_type=config.model_type,
            hyperparameters={**config.hyperparameters, **params},
            cross_validation_folds=config.cross_validation_folds,
            early_stopping=config.early_stopping,
            early_stopping_patience=config.early_stopping_patience,
            random_state=config.random_state
        )
        
        return model_config
    
    def get_all_configs(self) -> dict:
        """Get all configurations as dictionary"""
        return {
            'data_ingestion': self.get_data_ingestion_config(),
            'data_transformation': self.get_data_transformation_config(),
            'model_trainer': self.get_model_trainer_config(),
            'model_evaluation': self.get_model_evaluation_config(),
            'risk_predictor': self.get_risk_predictor_config(),
            'webapp': self.get_webapp_config(),
            'logging': self.get_logging_config(),
            'feature_engineering': self.get_feature_engineering_config(),
            'validation': self.get_validation_config(),
            'model': self.get_model_config()
        }
    
    def update_config(self, section: str, key: str, value):
        """Update configuration value"""
        try:
            if hasattr(self.config, section):
                section_config = getattr(self.config, section)
                if hasattr(section_config, key):
                    setattr(section_config, key, value)
                    return True
            return False
        except Exception as e:
            raise Exception(f"Error updating config: {e}")
    
    def validate_config(self) -> dict:
        """Validate all configurations"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': []
        }
        
        try:
            # Validate paths exist
            if not Path(self.config.artifacts_root).exists():
                validation_results['warnings'].append(f"Artifacts root directory does not exist: {self.config.artifacts_root}")
            
            # Validate required sections
            required_sections = ['data_ingestion', 'data_transformation', 'model_trainer', 'model_evaluation']
            for section in required_sections:
                if not hasattr(self.config, section):
                    validation_results['errors'].append(f"Missing required configuration section: {section}")
                    validation_results['valid'] = False
            
            # Validate model parameters
            if hasattr(self.params, 'ModelTrainer'):
                if not hasattr(self.params.ModelTrainer, 'expected_accuracy'):
                    validation_results['warnings'].append("Expected accuracy not specified in ModelTrainer params")
            
        except Exception as e:
            validation_results['errors'].append(f"Configuration validation error: {e}")
            validation_results['valid'] = False
        
        return validation_results
    
    def export_config(self, filepath: Path):
        """Export current configuration to file"""
        try:
            config_dict = {
                'config': self.config,
                'params': self.params,
                'schema': self.schema
            }
            
            import json
            with open(filepath, 'w') as f:
                json.dump(config_dict, f, indent=2, default=str)
                
        except Exception as e:
            raise Exception(f"Error exporting configuration: {e}")
    
    def load_environment_config(self):
        """Load configuration from environment variables"""
        env_mappings = {
            'ARTIFACTS_ROOT': ('config', 'artifacts_root'),
            'MODEL_NAME': ('config', 'model_trainer', 'model_name'),
            'EXPECTED_ACCURACY': ('params', 'ModelTrainer', 'expected_accuracy'),
            'APP_HOST': ('config', 'webapp', 'app_host'),
            'APP_PORT': ('config', 'webapp', 'app_port'),
            'DEBUG_MODE': ('config', 'webapp', 'debug_mode')
        }
        
        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value:
                try:
                    # Navigate to the config location and update
                    current = self.config if config_path[0] == 'config' else self.params
                    for key in config_path[1:-1]:
                        current = getattr(current, key)
                    
                    # Convert value to appropriate type
                    if env_var in ['APP_PORT', 'EXPECTED_ACCURACY']:
                        env_value = float(env_value) if '.' in env_value else int(env_value)
                    elif env_var == 'DEBUG_MODE':
                        env_value = env_value.lower() in ['true', '1', 'yes']
                    
                    setattr(current, config_path[-1], env_value)
                    
                except Exception as e:
                    print(f"Warning: Could not set {env_var} from environment: {e}")
    
    def __str__(self):
        """String representation of configuration manager"""
        return f"ConfigurationManager(artifacts_root='{self.config.artifacts_root}')"
    
    def __repr__(self):
        """Representation of configuration manager"""
        return self.__str__()
