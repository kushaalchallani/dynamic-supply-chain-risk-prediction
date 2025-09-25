from pathlib import Path

# File paths
CONFIG_FILE_PATH = Path("config/config.yaml")
PARAMS_FILE_PATH = Path("params.yaml")
SCHEMA_FILE_PATH = Path("schema.yaml")

# Directory paths
ARTIFACTS_ROOT = "artifacts"
DATA_ROOT = "data"
LOGS_ROOT = "logs"
MODELS_ROOT = "models"
REPORTS_ROOT = "reports"

# Model related constants
TARGET_COLUMN = "risk_score"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature names
NUMERICAL_FEATURES = [
    'financial_health_score',
    'delivery_performance', 
    'quality_score',
    'price_volatility',
    'geopolitical_risk',
    'weather_impact_score',
    'lead_time_days',
    'inventory_turnover'
]

CATEGORICAL_FEATURES = [
    'country',
    'supplier_tier'
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Risk categories
RISK_CATEGORIES = {
    'LOW': (0, 33),
    'MEDIUM': (34, 66),
    'HIGH': (67, 100)
}

# Model performance thresholds
MIN_R2_SCORE = 0.6
MIN_ACCURACY = 0.7
MAX_RMSE = 15.0

# Data validation constants
MAX_MISSING_PERCENTAGE = 20.0
MIN_DATA_QUALITY_SCORE = 70.0
OUTLIER_THRESHOLD = 3.0

# API constants
API_VERSION = "v1"
DEFAULT_TIMEOUT = 30
MAX_BATCH_SIZE = 1000
DEFAULT_CONFIDENCE_THRESHOLD = 0.7

# File formats
SUPPORTED_FILE_FORMATS = ['.csv', '.xlsx', '.xls', '.json']
MAX_FILE_SIZE_MB = 50

# Logging constants
DEFAULT_LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
MAX_LOG_FILE_SIZE_MB = 10
LOG_BACKUP_COUNT = 5

# Database constants (for future use)
DEFAULT_DB_TYPE = "sqlite"
DEFAULT_DB_NAME = "supply_chain_risk.db"

# Monitoring constants
DEFAULT_DRIFT_THRESHOLD = 0.05
DEFAULT_PERFORMANCE_THRESHOLD = 0.1
DEFAULT_MONITORING_INTERVAL_HOURS = 24

# Web application constants
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
DEFAULT_DEBUG = False

# Model file extensions
MODEL_FILE_EXTENSION = ".pkl"
PREPROCESSOR_FILE_EXTENSION = ".pkl"
SCALER_FILE_EXTENSION = ".pkl"

# Data file names
RAW_DATA_FILE = "raw_data.csv"
PROCESSED_DATA_FILE = "processed_data.csv"
TRAIN_DATA_FILE = "train_data.npy"
TEST_DATA_FILE = "test_data.npy"

# Model file names
TRAINED_MODEL_FILE = "trained_model.pkl"
PREPROCESSOR_FILE = "preprocessor.pkl"
SCALER_FILE = "scaler.pkl"

# Report file names
EVALUATION_REPORT_FILE = "evaluation_report.json"
FEATURE_IMPORTANCE_FILE = "feature_importance.csv"
MODEL_METRICS_FILE = "model_metrics.json"

# Prediction output columns
PREDICTION_OUTPUT_COLUMNS = [
    'supplier_id',
    'supplier_name', 
    'predicted_risk_score',
    'predicted_risk_category',
    'confidence_score',
    'key_risk_factors',
    'recommendations'
]

# Error messages
ERROR_MESSAGES = {
    'FILE_NOT_FOUND': "File not found: {}",
    'INVALID_FILE_FORMAT': "Invalid file format. Supported formats: {}",
    'MODEL_NOT_TRAINED': "Model not trained. Please train the model first.",
    'INVALID_INPUT_DATA': "Invalid input data format",
    'PREDICTION_FAILED': "Prediction failed: {}",
    'CONFIG_LOAD_ERROR': "Error loading configuration: {}",
    'DATA_VALIDATION_FAILED': "Data validation failed: {}"
}

# Success messages
SUCCESS_MESSAGES = {
    'DATA_LOADED': "Data loaded successfully",
    'MODEL_TRAINED': "Model trained successfully",
    'PREDICTION_COMPLETED': "Prediction completed successfully",
    'FILE_SAVED': "File saved successfully: {}",
    'PIPELINE_COMPLETED': "Pipeline completed successfully"
}

# Warning messages
WARNING_MESSAGES = {
    'LOW_MODEL_PERFORMANCE': "Model performance is below expected threshold",
    'HIGH_MISSING_DATA': "High percentage of missing data detected: {}%",
    'OUTLIERS_DETECTED': "Outliers detected in {} features",
    'DATA_DRIFT_DETECTED': "Data drift detected in {} features",
    'LOW_CONFIDENCE': "Low prediction confidence: {}"
}

# Environment variable names
ENV_VARS = {
    'ARTIFACTS_ROOT': 'ARTIFACTS_ROOT',
    'MODEL_PATH': 'MODEL_PATH',
    'DATA_PATH': 'DATA_PATH',
    'LOG_LEVEL': 'LOG_LEVEL',
    'DEBUG': 'DEBUG',
    'API_KEY': 'API_KEY'
}

# Default values
DEFAULT_VALUES = {
    'financial_health_score': 75.0,
    'delivery_performance': 85.0,
    'quality_score': 80.0,
    'price_volatility': 2.0,
    'geopolitical_risk': 5.0,
    'weather_impact_score': 3.0,
    'lead_time_days': 30.0,
    'inventory_turnover': 6.0,
    'country': 'USA',
    'supplier_tier': 'Tier_1'
}
