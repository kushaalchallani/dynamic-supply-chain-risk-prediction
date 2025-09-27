import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import ModelEvaluationConfig
from supply_chain_risk_prediction.utils.common import load_bin, save_json, create_directories
import json


class ModelEvaluation:
    """Model evaluation component for supply chain risk prediction"""
    
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config
    
    def evaluate_regression_metrics(self, y_true, y_pred):
        """Calculate regression evaluation metrics"""
        try:
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            # Additional custom metrics for risk prediction
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            
            # Risk classification accuracy (Low: 0-33, Medium: 33-66, High: 66-100)
            y_true_class = np.digitize(y_true, bins=[33, 66]) - 1
            y_pred_class = np.digitize(y_pred, bins=[33, 66]) - 1
            
            classification_accuracy = np.mean(y_true_class == y_pred_class)
            
            return {
                'RMSE': float(rmse),
                'MAE': float(mae),
                'R2_Score': float(r2),
                'MAPE': float(mape),
                'Classification_Accuracy': float(classification_accuracy)
            }
            
        except Exception as e:
            logger.error(f"Error calculating regression metrics: {str(e)}")
            raise e
    
    def create_evaluation_plots(self, y_true, y_pred, save_dir):
        """Create evaluation plots"""
        try:
            create_directories([save_dir])
            
            # Set style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # 1. Actual vs Predicted scatter plot
            plt.figure(figsize=(10, 8))
            plt.scatter(y_true, y_pred, alpha=0.6)
            plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
            plt.xlabel('Actual Risk Score')
            plt.ylabel('Predicted Risk Score')
            plt.title('Actual vs Predicted Risk Scores')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'actual_vs_predicted.png'))
            plt.close()
            
            # 2. Residual plot
            residuals = y_true - y_pred
            plt.figure(figsize=(10, 6))
            plt.scatter(y_pred, residuals, alpha=0.6)
            plt.axhline(y=0, color='r', linestyle='--')
            plt.xlabel('Predicted Risk Score')
            plt.ylabel('Residuals')
            plt.title('Residual Plot')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'residual_plot.png'))
            plt.close()
            
            # 3. Distribution of residuals
            plt.figure(figsize=(10, 6))
            plt.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
            plt.xlabel('Residuals')
            plt.ylabel('Frequency')
            plt.title('Distribution of Residuals')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'residuals_distribution.png'))
            plt.close()
            
            # 4. Risk category confusion matrix
            y_true_class = np.digitize(y_true, bins=[33, 66]) - 1
            y_pred_class = np.digitize(y_pred, bins=[33, 66]) - 1
            
            cm = confusion_matrix(y_true_class, y_pred_class)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Low', 'Medium', 'High'],
                       yticklabels=['Low', 'Medium', 'High'])
            plt.xlabel('Predicted Risk Category')
            plt.ylabel('Actual Risk Category')
            plt.title('Risk Category Confusion Matrix')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
            plt.close()
            
            logger.info(f"Evaluation plots saved to {save_dir}")
            
        except Exception as e:
            logger.error(f"Error creating evaluation plots: {str(e)}")
            raise e
    
    def initiate_model_evaluation(self, train_array, test_array):
        """Main method to initiate model evaluation"""
        try:
            logger.info("Starting model evaluation")
            
            # Load the trained model
            model = load_bin(self.config.model_path)
            
            # Split features and target
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )
            
            # Make predictions
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            
            # Calculate metrics for both train and test sets
            train_metrics = self.evaluate_regression_metrics(y_train, train_pred)
            test_metrics = self.evaluate_regression_metrics(y_test, test_pred)
            
            logger.info("Training Set Metrics:")
            for metric, value in train_metrics.items():
                logger.info(f"{metric}: {value:.4f}")
            
            logger.info("Test Set Metrics:")
            for metric, value in test_metrics.items():
                logger.info(f"{metric}: {value:.4f}")
            
            # Create evaluation plots
            plots_dir = os.path.join(self.config.root_dir, "plots")
            self.create_evaluation_plots(y_test, test_pred, plots_dir)
            
            # Create comprehensive evaluation report
            evaluation_report = {
                'model_path': str(self.config.model_path),
                'training_metrics': train_metrics,
                'test_metrics': test_metrics,
                'data_info': {
                    'train_samples': len(X_train),
                    'test_samples': len(X_test),
                    'features': X_train.shape[1]
                },
                'evaluation_summary': {
                    'overfit_check': {
                        'train_test_r2_diff': float(train_metrics['R2_Score'] - test_metrics['R2_Score']),
                        'is_overfitting': bool(train_metrics['R2_Score'] - test_metrics['R2_Score'] > 0.1)
                    },
                    'model_quality': self.assess_model_quality(test_metrics),
                    'recommendations': self.get_recommendations(train_metrics, test_metrics)
                }
            }
            
            # Save evaluation report
            create_directories([self.config.root_dir])
            report_path = os.path.join(self.config.root_dir, "evaluation_report.json")
            save_json(report_path, evaluation_report)
            
            # Feature importance (if available)
            if hasattr(model, 'feature_importances_'):
                feature_importance = model.feature_importances_
                feature_names = [f'feature_{i}' for i in range(len(feature_importance))]
                
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': feature_importance
                }).sort_values('importance', ascending=False)
                
                # Save feature importance
                importance_path = os.path.join(self.config.root_dir, "feature_importance.csv")
                importance_df.to_csv(importance_path, index=False)
                
                # Plot feature importance
                plt.figure(figsize=(12, 8))
                sns.barplot(data=importance_df.head(10), x='importance', y='feature')
                plt.title('Top 10 Feature Importance')
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, 'feature_importance.png'))
                plt.close()
                
                evaluation_report['feature_importance'] = importance_df.to_dict('records')
            
            logger.info("Model evaluation completed successfully")
            logger.info(f"Evaluation report saved to {report_path}")
            
            return test_metrics
            
        except Exception as e:
            logger.error(f"Error in model evaluation: {str(e)}")
            raise e
    
    def assess_model_quality(self, metrics):
        """Assess overall model quality"""
        r2_score = metrics['R2_Score']
        mape = metrics['MAPE']
        classification_acc = metrics['Classification_Accuracy']
        
        if r2_score >= 0.8 and mape <= 10 and classification_acc >= 0.8:
            return "Excellent"
        elif r2_score >= 0.6 and mape <= 20 and classification_acc >= 0.7:
            return "Good"
        elif r2_score >= 0.4 and mape <= 30 and classification_acc >= 0.6:
            return "Fair"
        else:
            return "Poor"
    
    def get_recommendations(self, train_metrics, test_metrics):
        """Generate recommendations based on evaluation results"""
        recommendations = []
        
        r2_diff = train_metrics['R2_Score'] - test_metrics['R2_Score']
        
        if r2_diff > 0.1:
            recommendations.append("Model shows signs of overfitting. Consider regularization or reducing model complexity.")
        
        if test_metrics['R2_Score'] < 0.5:
            recommendations.append("Low R2 score indicates poor model performance. Consider feature engineering or trying different algorithms.")
        
        if test_metrics['MAPE'] > 25:
            recommendations.append("High MAPE indicates large prediction errors. Review feature quality and model selection.")
        
        if test_metrics['Classification_Accuracy'] < 0.7:
            recommendations.append("Low classification accuracy for risk categories. Consider threshold optimization or ensemble methods.")
        
        if not recommendations:
            recommendations.append("Model performance is satisfactory. Consider A/B testing for production deployment.")
        
        return recommendations
