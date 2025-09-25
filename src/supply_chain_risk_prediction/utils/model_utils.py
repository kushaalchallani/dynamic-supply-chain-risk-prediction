import numpy as np
import pandas as pd
import joblib
import json
from typing import Dict, List, Tuple, Any, Optional
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, confusion_matrix, accuracy_score
)
from sklearn.model_selection import cross_val_score, learning_curve
import matplotlib.pyplot as plt
import seaborn as sns
from supply_chain_risk_prediction.logging import logger


def evaluate_regression_model(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model") -> Dict[str, float]:
    """Evaluate regression model performance
    
    Args:
        y_true (np.ndarray): true values
        y_pred (np.ndarray): predicted values
        model_name (str): name of the model
        
    Returns:
        Dict[str, float]: evaluation metrics
    """
    try:
        metrics = {
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'r2_score': float(r2_score(y_true, y_pred)),
            'mape': float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
            'max_error': float(np.max(np.abs(y_true - y_pred))),
            'mean_residual': float(np.mean(y_true - y_pred)),
            'std_residual': float(np.std(y_true - y_pred))
        }
        
        logger.info(f"{model_name} Regression Metrics:")
        logger.info(f"RMSE: {metrics['rmse']:.4f}")
        logger.info(f"MAE: {metrics['mae']:.4f}")
        logger.info(f"R² Score: {metrics['r2_score']:.4f}")
        logger.info(f"MAPE: {metrics['mape']:.2f}%")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error evaluating regression model: {e}")
        raise e


def evaluate_classification_model(y_true: np.ndarray, y_pred: np.ndarray, 
                                model_name: str = "Model",
                                labels: Optional[List[str]] = None) -> Dict[str, Any]:
    """Evaluate classification model performance
    
    Args:
        y_true (np.ndarray): true labels
        y_pred (np.ndarray): predicted labels
        model_name (str): name of the model
        labels (Optional[List[str]]): class labels
        
    Returns:
        Dict[str, Any]: evaluation metrics
    """
    try:
        accuracy = accuracy_score(y_true, y_pred)
        conf_matrix = confusion_matrix(y_true, y_pred)
        class_report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
        
        metrics = {
            'accuracy': float(accuracy),
            'confusion_matrix': conf_matrix.tolist(),
            'classification_report': class_report
        }
        
        logger.info(f"{model_name} Classification Metrics:")
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Classification Report:\n{classification_report(y_true, y_pred, target_names=labels)}")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error evaluating classification model: {e}")
        raise e


def cross_validate_model(model, X: np.ndarray, y: np.ndarray, cv: int = 5, 
                        scoring: str = 'r2') -> Dict[str, float]:
    """Perform cross-validation on model
    
    Args:
        model: scikit-learn model
        X (np.ndarray): features
        y (np.ndarray): target
        cv (int): number of folds
        scoring (str): scoring metric
        
    Returns:
        Dict[str, float]: cross-validation results
    """
    try:
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        
        results = {
            'cv_scores': cv_scores.tolist(),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'cv_min': float(cv_scores.min()),
            'cv_max': float(cv_scores.max())
        }
        
        logger.info(f"Cross-validation results ({cv}-fold, {scoring}):")
        logger.info(f"Mean: {results['cv_mean']:.4f} (+/- {results['cv_std'] * 2:.4f})")
        logger.info(f"Range: [{results['cv_min']:.4f}, {results['cv_max']:.4f}]")
        
        return results
        
    except Exception as e:
        logger.error(f"Error in cross-validation: {e}")
        raise e


def plot_learning_curve(model, X: np.ndarray, y: np.ndarray, 
                       title: str = "Learning Curve", cv: int = 5,
                       save_path: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Generate and plot learning curve
    
    Args:
        model: scikit-learn model
        X (np.ndarray): features
        y (np.ndarray): target
        title (str): plot title
        cv (int): number of CV folds
        save_path (Optional[str]): path to save plot
        
    Returns:
        Dict[str, np.ndarray]: learning curve data
    """
    try:
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=cv, n_jobs=-1, 
            train_sizes=np.linspace(0.1, 1.0, 10)
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Score')
        plt.title(title)
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Learning curve saved to: {save_path}")
        
        plt.close()
        
        return {
            'train_sizes': train_sizes,
            'train_scores': train_scores,
            'val_scores': val_scores,
            'train_mean': train_mean,
            'train_std': train_std,
            'val_mean': val_mean,
            'val_std': val_std
        }
        
    except Exception as e:
        logger.error(f"Error plotting learning curve: {e}")
        raise e


def plot_feature_importance(model, feature_names: List[str], 
                          title: str = "Feature Importance",
                          top_n: int = 10,
                          save_path: Optional[str] = None) -> pd.DataFrame:
    """Plot feature importance
    
    Args:
        model: trained model with feature_importances_ attribute
        feature_names (List[str]): list of feature names
        title (str): plot title
        top_n (int): number of top features to show
        save_path (Optional[str]): path to save plot
        
    Returns:
        pd.DataFrame: feature importance dataframe
    """
    try:
        if not hasattr(model, 'feature_importances_'):
            logger.warning("Model does not have feature_importances_ attribute")
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Plot top N features
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(top_n)
        sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
        plt.title(f"{title} (Top {top_n})")
        plt.xlabel('Importance')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to: {save_path}")
        
        plt.close()
        
        logger.info(f"Top 5 most important features:")
        for idx, row in importance_df.head(5).iterrows():
            logger.info(f"{row['feature']}: {row['importance']:.4f}")
        
        return importance_df
        
    except Exception as e:
        logger.error(f"Error plotting feature importance: {e}")
        raise e


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, 
                  title: str = "Residual Plot",
                  save_path: Optional[str] = None) -> Dict[str, float]:
    """Plot residuals for regression model
    
    Args:
        y_true (np.ndarray): true values
        y_pred (np.ndarray): predicted values
        title (str): plot title
        save_path (Optional[str]): path to save plot
        
    Returns:
        Dict[str, float]: residual statistics
    """
    try:
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Residuals vs Predicted
        axes[0, 0].scatter(y_pred, residuals, alpha=0.6)
        axes[0, 0].axhline(y=0, color='red', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Values')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals vs Predicted')
        
        # Histogram of residuals
        axes[0, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of Residuals')
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot')
        
        # Actual vs Predicted
        axes[1, 1].scatter(y_true, y_pred, alpha=0.6)
        axes[1, 1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[1, 1].set_xlabel('Actual Values')
        axes[1, 1].set_ylabel('Predicted Values')
        axes[1, 1].set_title('Actual vs Predicted')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Residual plots saved to: {save_path}")
        
        plt.close()
        
        # Calculate residual statistics
        residual_stats = {
            'mean_residual': float(np.mean(residuals)),
            'std_residual': float(np.std(residuals)),
            'max_abs_residual': float(np.max(np.abs(residuals))),
            'residual_range': float(np.max(residuals) - np.min(residuals))
        }
        
        return residual_stats
        
    except Exception as e:
        logger.error(f"Error plotting residuals: {e}")
        raise e


def save_model_metadata(model, metadata: Dict[str, Any], file_path: str):
    """Save model metadata to JSON file
    
    Args:
        model: trained model
        metadata (Dict[str, Any]): model metadata
        file_path (str): path to save metadata
    """
    try:
        # Add model-specific metadata
        full_metadata = {
            'model_type': str(type(model).__name__),
            'model_parameters': model.get_params() if hasattr(model, 'get_params') else {},
            'training_timestamp': pd.Timestamp.now().isoformat(),
            **metadata
        }
        
        with open(file_path, 'w') as f:
            json.dump(full_metadata, f, indent=2, default=str)
        
        logger.info(f"Model metadata saved to: {file_path}")
        
    except Exception as e:
        logger.error(f"Error saving model metadata: {e}")
        raise e


def load_model_metadata(file_path: str) -> Dict[str, Any]:
    """Load model metadata from JSON file
    
    Args:
        file_path (str): path to metadata file
        
    Returns:
        Dict[str, Any]: loaded metadata
    """
    try:
        with open(file_path, 'r') as f:
            metadata = json.load(f)
        
        logger.info(f"Model metadata loaded from: {file_path}")
        return metadata
        
    except Exception as e:
        logger.error(f"Error loading model metadata: {e}")
        raise e


def compare_models(models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray,
                  metric: str = 'r2_score') -> pd.DataFrame:
    """Compare multiple models on test data
    
    Args:
        models (Dict[str, Any]): dictionary of model name -> model object
        X_test (np.ndarray): test features
        y_test (np.ndarray): test target
        metric (str): primary metric for comparison
        
    Returns:
        pd.DataFrame: comparison results
    """
    try:
        results = []
        
        for name, model in models.items():
            try:
                y_pred = model.predict(X_test)
                metrics = evaluate_regression_model(y_test, y_pred, name)
                metrics['model_name'] = name
                results.append(metrics)
            except Exception as e:
                logger.warning(f"Error evaluating model {name}: {e}")
                continue
        
        if not results:
            logger.error("No models were successfully evaluated")
            return pd.DataFrame()
        
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values(metric, ascending=False)
        
        logger.info(f"Model Comparison Results (sorted by {metric}):")
        logger.info(f"\n{comparison_df[['model_name', 'rmse', 'mae', 'r2_score', 'mape']].to_string(index=False)}")
        
        return comparison_df
        
    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        raise e


def detect_model_drift(model, X_new: np.ndarray, y_new: np.ndarray,
                      baseline_metrics: Dict[str, float],
                      threshold: float = 0.05) -> Dict[str, Any]:
    """Detect model performance drift
    
    Args:
        model: trained model
        X_new (np.ndarray): new features
        y_new (np.ndarray): new target values
        baseline_metrics (Dict[str, float]): baseline performance metrics
        threshold (float): drift detection threshold
        
    Returns:
        Dict[str, Any]: drift detection results
    """
    try:
        # Predict on new data
        y_pred_new = model.predict(X_new)
        
        # Calculate new metrics
        new_metrics = evaluate_regression_model(y_new, y_pred_new, "New Data")
        
        # Compare with baseline
        drift_results = {
            'drift_detected': False,
            'baseline_metrics': baseline_metrics,
            'new_metrics': new_metrics,
            'metric_changes': {},
            'drifted_metrics': []
        }
        
        for metric, baseline_value in baseline_metrics.items():
            if metric in new_metrics:
                new_value = new_metrics[metric]
                change = abs((new_value - baseline_value) / baseline_value)
                
                drift_results['metric_changes'][metric] = {
                    'baseline': baseline_value,
                    'new': new_value,
                    'change_percentage': change * 100,
                    'drift_detected': change > threshold
                }
                
                if change > threshold:
                    drift_results['drifted_metrics'].append(metric)
                    drift_results['drift_detected'] = True
        
        if drift_results['drift_detected']:
            logger.warning(f"Model drift detected! Drifted metrics: {drift_results['drifted_metrics']}")
        else:
            logger.info("No significant model drift detected")
        
        return drift_results
        
    except Exception as e:
        logger.error(f"Error detecting model drift: {e}")
        raise e


def calculate_model_confidence(model, X: np.ndarray, method: str = 'std') -> np.ndarray:
    """Calculate prediction confidence scores
    
    Args:
        model: trained model
        X (np.ndarray): input features
        method (str): confidence calculation method
        
    Returns:
        np.ndarray: confidence scores
    """
    try:
        if hasattr(model, 'predict_proba'):
            # For classification models
            probabilities = model.predict_proba(X)
            confidence = np.max(probabilities, axis=1)
            
        elif hasattr(model, 'estimators_'):
            # For ensemble models (Random Forest, etc.)
            predictions = np.array([estimator.predict(X) for estimator in model.estimators_])
            
            if method == 'std':
                # Lower standard deviation = higher confidence
                confidence = 1 / (1 + np.std(predictions, axis=0))
            elif method == 'range':
                # Smaller range = higher confidence
                pred_range = np.max(predictions, axis=0) - np.min(predictions, axis=0)
                confidence = 1 / (1 + pred_range)
            else:
                raise ValueError("Method must be 'std' or 'range'")
                
        else:
            logger.warning("Cannot calculate confidence for this model type")
            return np.ones(len(X)) * 0.5  # Default medium confidence
        
        logger.info(f"Confidence scores calculated using {method} method")
        logger.info(f"Mean confidence: {np.mean(confidence):.4f}")
        logger.info(f"Confidence range: [{np.min(confidence):.4f}, {np.max(confidence):.4f}]")
        
        return confidence
        
    except Exception as e:
        logger.error(f"Error calculating model confidence: {e}")
        raise e
