from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np


@dataclass
class DataIngestionArtifact:
    """Artifact class for data ingestion component"""
    ingested_data_file_path: Path
    raw_data_file_path: Path
    ingestion_status: bool
    message: str
    data_shape: tuple
    data_columns: List[str]
    ingestion_timestamp: str


@dataclass
class DataValidationArtifact:
    """Artifact class for data validation component"""
    validation_status: bool
    validation_report_file_path: Path
    schema_validation_status: bool
    data_quality_score: float
    missing_values_report: Dict[str, float]
    outliers_report: Dict[str, int]
    data_drift_report: Optional[Dict[str, Any]]
    validation_timestamp: str
    message: str


@dataclass
class DataTransformationArtifact:
    """Artifact class for data transformation component"""
    transformed_object_file_path: Path
    transformed_train_file_path: Path
    transformed_test_file_path: Path
    preprocessor_object_file_path: Path
    feature_names: List[str]
    target_column: str
    transformation_status: bool
    train_shape: tuple
    test_shape: tuple
    transformation_timestamp: str
    scaling_method: str
    encoding_info: Dict[str, Any]
    message: str


@dataclass
class ModelTrainerArtifact:
    """Artifact class for model trainer component"""
    trained_model_file_path: Path
    model_name: str
    model_score: float
    model_hyperparameters: Dict[str, Any]
    training_metrics: Dict[str, float]
    cross_validation_score: float
    feature_importance: Optional[Dict[str, float]]
    training_duration: float
    training_status: bool
    training_timestamp: str
    model_size_mb: float
    message: str


@dataclass
class ModelEvaluationArtifact:
    """Artifact class for model evaluation component"""
    evaluation_report_file_path: Path
    model_evaluation_score: float
    test_metrics: Dict[str, float]
    train_metrics: Dict[str, float]
    is_model_accepted: bool
    model_performance_grade: str  # 'Excellent', 'Good', 'Fair', 'Poor'
    residual_analysis: Dict[str, Any]
    feature_importance_analysis: Dict[str, float]
    model_insights: List[str]
    evaluation_plots_dir: Path
    evaluation_timestamp: str
    drift_detected: bool
    model_stability_score: float
    message: str


@dataclass
class RiskPredictionArtifact:
    """Artifact class for risk prediction component"""
    prediction_file_path: Path
    predictions: np.ndarray
    prediction_probabilities: Optional[np.ndarray]
    risk_categories: List[str]
    confidence_scores: np.ndarray
    prediction_insights: List[Dict[str, Any]]
    high_risk_suppliers: List[Dict[str, Any]]
    prediction_summary: Dict[str, Any]
    prediction_timestamp: str
    prediction_status: bool
    input_data_shape: tuple
    message: str


@dataclass
class TrainingPipelineArtifact:
    """Artifact class for complete training pipeline"""
    pipeline_name: str
    data_ingestion_artifact: DataIngestionArtifact
    data_transformation_artifact: DataTransformationArtifact
    model_trainer_artifact: ModelTrainerArtifact
    model_evaluation_artifact: ModelEvaluationArtifact
    pipeline_status: bool
    pipeline_duration: float
    pipeline_timestamp: str
    artifacts_dir: Path
    final_model_path: Path
    pipeline_metrics: Dict[str, float]
    pipeline_config: Dict[str, Any]
    message: str


@dataclass
class PredictionPipelineArtifact:
    """Artifact class for prediction pipeline"""
    pipeline_name: str
    risk_prediction_artifact: RiskPredictionArtifact
    batch_prediction_status: bool
    processed_records_count: int
    failed_records_count: int
    pipeline_duration: float
    pipeline_timestamp: str
    output_file_path: Path
    prediction_summary_report: Dict[str, Any]
    error_log: List[str]
    message: str


@dataclass
class ModelMonitoringArtifact:
    """Artifact class for model monitoring"""
    monitoring_report_file_path: Path
    model_drift_detected: bool
    data_drift_detected: bool
    performance_degradation: bool
    current_model_score: float
    baseline_model_score: float
    score_difference: float
    drift_metrics: Dict[str, float]
    alert_triggered: bool
    monitoring_timestamp: str
    recommendations: List[str]
    next_monitoring_schedule: str
    monitoring_status: bool
    message: str


@dataclass
class FeatureEngineeringArtifact:
    """Artifact class for feature engineering"""
    engineered_features_file_path: Path
    feature_engineering_object_file_path: Path
    original_feature_count: int
    engineered_feature_count: int
    feature_engineering_methods: List[str]
    feature_selection_results: Optional[Dict[str, Any]]
    feature_importance_scores: Dict[str, float]
    correlation_analysis: Dict[str, Any]
    feature_engineering_timestamp: str
    feature_engineering_status: bool
    message: str


@dataclass
class DataQualityArtifact:
    """Artifact class for data quality assessment"""
    data_quality_report_file_path: Path
    overall_quality_score: float
    missing_data_percentage: float
    duplicate_records_count: int
    outliers_percentage: float
    data_consistency_score: float
    schema_compliance_score: float
    data_freshness_score: float
    quality_issues: List[Dict[str, Any]]
    quality_recommendations: List[str]
    quality_timestamp: str
    quality_status: bool
    message: str


@dataclass
class ExperimentArtifact:
    """Artifact class for experiment tracking"""
    experiment_id: str
    experiment_name: str
    run_id: str
    experiment_config: Dict[str, Any]
    model_metrics: Dict[str, float]
    model_parameters: Dict[str, Any]
    artifacts_logged: List[str]
    experiment_duration: float
    experiment_status: bool
    experiment_timestamp: str
    experiment_tags: Dict[str, str]
    model_registry_info: Optional[Dict[str, Any]]
    message: str


@dataclass
class APIResponseArtifact:
    """Artifact class for API responses"""
    request_id: str
    response_status: str
    prediction_results: Dict[str, Any]
    processing_time: float
    model_version: str
    confidence_score: float
    risk_category: str
    recommendations: List[str]
    input_validation_status: bool
    error_details: Optional[Dict[str, Any]]
    timestamp: str
    message: str


@dataclass
class BatchProcessingArtifact:
    """Artifact class for batch processing"""
    batch_id: str
    input_file_path: Path
    output_file_path: Path
    processed_records_count: int
    successful_predictions: int
    failed_predictions: int
    processing_duration: float
    batch_statistics: Dict[str, Any]
    error_summary: Dict[str, Any]
    processing_timestamp: str
    processing_status: bool
    message: str


@dataclass
class ModelDeploymentArtifact:
    """Artifact class for model deployment"""
    deployment_id: str
    model_path: Path
    deployment_config: Dict[str, Any]
    deployment_environment: str  # 'development', 'staging', 'production'
    service_url: Optional[str]
    health_check_status: bool
    load_test_results: Optional[Dict[str, Any]]
    deployment_timestamp: str
    deployment_status: bool
    rollback_available: bool
    deployment_logs: List[str]
    message: str


@dataclass
class ModelValidationArtifact:
    """Artifact class for model validation before deployment"""
    model_path: Path
    validation_tests_passed: int
    validation_tests_failed: int
    validation_test_results: Dict[str, Any]
    performance_benchmarks: Dict[str, float]
    model_compatibility_check: bool
    security_scan_results: Dict[str, Any]
    validation_score: float
    validation_status: bool
    validation_timestamp: str
    validation_recommendations: List[str]
    message: str
