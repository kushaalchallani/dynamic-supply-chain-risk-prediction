from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class DataIngestionConfig:
    """Configuration class for data ingestion component"""
    root_dir: Path
    source_URL: str
    local_data_file: Path
    unzip_dir: Path


@dataclass(frozen=True)
class DataValidationConfig:
    """Configuration class for data validation component"""
    root_dir: Path
    STATUS_FILE: str
    unzip_data_dir: Path
    all_schema: dict


@dataclass(frozen=True)
class DataTransformationConfig:
    """Configuration class for data transformation component"""
    root_dir: Path
    data_path: Path
    preprocessor_obj_file_path: Path
    train_data_path: Path
    test_data_path: Path
    test_size: float
    random_state: int


@dataclass(frozen=True)
class ModelTrainerConfig:
    """Configuration class for model trainer component"""
    root_dir: Path
    train_data_path: Path
    test_data_path: Path
    model_name: str
    target_column: str
    expected_accuracy: float
    trained_model_file_path: Path


@dataclass(frozen=True)
class ModelEvaluationConfig:
    """Configuration class for model evaluation component"""
    root_dir: Path
    test_data_path: Path
    model_path: Path
    all_params: dict
    metric_file_name: Path
    target_column: str
    mlflow_uri: str


@dataclass(frozen=True)
class RiskPredictorConfig:
    """Configuration class for risk predictor component"""
    root_dir: Path
    model_path: Path
    preprocessor_path: Path
    feature_names: List[str]
    target_column: str
    confidence_threshold: float


@dataclass(frozen=True)
class TrainingPipelineConfig:
    """Configuration class for training pipeline"""
    pipeline_name: str
    artifacts_dir: Path
    data_ingestion_config: DataIngestionConfig
    data_transformation_config: DataTransformationConfig
    model_trainer_config: ModelTrainerConfig
    model_evaluation_config: ModelEvaluationConfig


@dataclass(frozen=True)
class PredictionPipelineConfig:
    """Configuration class for prediction pipeline"""
    pipeline_name: str
    model_path: Path
    preprocessor_path: Path
    prediction_output_dir: Path
    batch_size: int
    confidence_threshold: float


@dataclass(frozen=True)
class WebAppConfig:
    """Configuration class for web application"""
    app_host: str
    app_port: int
    debug_mode: bool
    template_dir: Path
    static_dir: Path
    upload_dir: Path
    max_file_size: int  # in MB
    allowed_extensions: List[str]


@dataclass(frozen=True)
class LoggingConfig:
    """Configuration class for logging"""
    log_dir: Path
    log_file: str
    log_level: str
    log_format: str
    max_file_size: int  # in MB
    backup_count: int


@dataclass(frozen=True)
class DatabaseConfig:
    """Configuration class for database (if used)"""
    db_type: str  # 'sqlite', 'postgresql', 'mysql'
    db_host: Optional[str]
    db_port: Optional[int]
    db_name: str
    db_user: Optional[str]
    db_password: Optional[str]
    connection_string: Optional[str]


@dataclass(frozen=True)
class APIConfig:
    """Configuration class for API endpoints"""
    api_version: str
    api_prefix: str
    rate_limit: int  # requests per minute
    timeout: int  # in seconds
    max_payload_size: int  # in MB


@dataclass(frozen=True)
class MonitoringConfig:
    """Configuration class for model monitoring"""
    monitoring_enabled: bool
    drift_threshold: float
    performance_threshold: float
    monitoring_interval: int  # in hours
    alert_email: Optional[str]
    metrics_storage_dir: Path


@dataclass(frozen=True)
class SecurityConfig:
    """Configuration class for security settings"""
    api_key_required: bool
    api_key_header: str
    encryption_key: Optional[str]
    ssl_enabled: bool
    cors_enabled: bool
    allowed_origins: List[str]


@dataclass(frozen=True)
class CacheConfig:
    """Configuration class for caching"""
    cache_enabled: bool
    cache_type: str  # 'memory', 'redis', 'file'
    cache_ttl: int  # time to live in seconds
    cache_size: int  # maximum cache size
    cache_dir: Optional[Path]


@dataclass(frozen=True)
class ModelConfig:
    """Configuration class for specific model settings"""
    model_type: str
    hyperparameters: dict
    cross_validation_folds: int
    early_stopping: bool
    early_stopping_patience: int
    random_state: int


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Configuration class for feature engineering"""
    numerical_features: List[str]
    categorical_features: List[str]
    scaling_method: str  # 'standard', 'minmax', 'robust'
    encoding_method: str  # 'label', 'onehot', 'target'
    feature_selection: bool
    feature_selection_method: str
    n_features_to_select: Optional[int]


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration class for data validation"""
    validate_schema: bool
    schema_file_path: Path
    data_quality_threshold: float
    missing_value_threshold: float
    outlier_detection_method: str
    outlier_threshold: float


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration class for experiment tracking"""
    experiment_name: str
    experiment_description: str
    tracking_enabled: bool
    tracking_uri: str
    artifact_location: Path
    tags: dict
