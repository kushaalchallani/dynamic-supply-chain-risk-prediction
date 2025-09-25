import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
import joblib
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import ModelTrainerConfig
from supply_chain_risk_prediction.utils.common import save_bin, create_directories


class ModelTrainer:
    """Model trainer component for supply chain risk prediction"""
    
    def __init__(self, config: ModelTrainerConfig):
        self.config = config
        self.models = {
            'RandomForest': RandomForestRegressor(random_state=42),
            'GradientBoosting': GradientBoostingRegressor(random_state=42),
            'LinearRegression': LinearRegression()
        }
    
    def evaluate_model(self, y_true, y_pred):
        """Evaluate model performance"""
        try:
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            return {
                'RMSE': rmse,
                'MAE': mae,
                'R2_Score': r2
            }
        except Exception as e:
            logger.error(f"Error evaluating model: {str(e)}")
            raise e
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train multiple models and select the best one"""
        try:
            logger.info("Starting model training")
            
            model_performance = {}
            trained_models = {}
            
            for model_name, model in self.models.items():
                logger.info(f"Training {model_name}")
                
                # Train the model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                
                # Evaluate performance
                train_metrics = self.evaluate_model(y_train, y_train_pred)
                test_metrics = self.evaluate_model(y_test, y_test_pred)
                
                model_performance[model_name] = {
                    'train_metrics': train_metrics,
                    'test_metrics': test_metrics,
                    'model': model
                }
                
                trained_models[model_name] = model
                
                logger.info(f"{model_name} - Train RMSE: {train_metrics['RMSE']:.4f}, Test RMSE: {test_metrics['RMSE']:.4f}")
                logger.info(f"{model_name} - Train R2: {train_metrics['R2_Score']:.4f}, Test R2: {test_metrics['R2_Score']:.4f}")
            
            # Select best model based on test RMSE
            best_model_name = min(model_performance.keys(), 
                                key=lambda k: model_performance[k]['test_metrics']['RMSE'])
            
            best_model = model_performance[best_model_name]['model']
            
            logger.info(f"Best model: {best_model_name}")
            logger.info(f"Best model test RMSE: {model_performance[best_model_name]['test_metrics']['RMSE']:.4f}")
            logger.info(f"Best model test R2: {model_performance[best_model_name]['test_metrics']['R2_Score']:.4f}")
            
            return best_model, model_performance, best_model_name
            
        except Exception as e:
            logger.error(f"Error in model training: {str(e)}")
            raise e
    
    def hyperparameter_tuning(self, model, X_train, y_train):
        """Perform hyperparameter tuning for the best model"""
        try:
            logger.info("Starting hyperparameter tuning")
            
            if isinstance(model, RandomForestRegressor):
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            elif isinstance(model, GradientBoostingRegressor):
                param_grid = {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.15],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 0.9, 1.0]
                }
            else:
                # For LinearRegression, no hyperparameter tuning needed
                return model
            
            grid_search = GridSearchCV(
                model, 
                param_grid, 
                cv=3, 
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best cross-validation score: {-grid_search.best_score_:.4f}")
            
            return grid_search.best_estimator_
            
        except Exception as e:
            logger.error(f"Error in hyperparameter tuning: {str(e)}")
            return model  # Return original model if tuning fails
    
    def initiate_model_trainer(self, train_array, test_array):
        """Main method to initiate model training"""
        try:
            logger.info("Starting model trainer")
            
            # Split features and target
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )
            
            logger.info(f"Training data shape: {X_train.shape}")
            logger.info(f"Test data shape: {X_test.shape}")
            
            # Train models
            best_model, model_performance, best_model_name = self.train_models(
                X_train, y_train, X_test, y_test
            )
            
            # Hyperparameter tuning for the best model
            tuned_model = self.hyperparameter_tuning(best_model, X_train, y_train)
            
            # Final evaluation with tuned model
            final_train_pred = tuned_model.predict(X_train)
            final_test_pred = tuned_model.predict(X_test)
            
            final_train_metrics = self.evaluate_model(y_train, final_train_pred)
            final_test_metrics = self.evaluate_model(y_test, final_test_pred)
            
            logger.info(f"Final model performance:")
            logger.info(f"Train RMSE: {final_train_metrics['RMSE']:.4f}")
            logger.info(f"Test RMSE: {final_test_metrics['RMSE']:.4f}")
            logger.info(f"Train R2: {final_train_metrics['R2_Score']:.4f}")
            logger.info(f"Test R2: {final_test_metrics['R2_Score']:.4f}")
            
            # Check if model meets expected accuracy
            if final_test_metrics['R2_Score'] < self.config.expected_accuracy:
                logger.warning(f"Model R2 score {final_test_metrics['R2_Score']:.4f} is below expected accuracy {self.config.expected_accuracy}")
            
            # Create directories
            create_directories([os.path.dirname(self.config.trained_model_file_path)])
            
            # Save the model
            save_bin(tuned_model, self.config.trained_model_file_path)
            
            # Save model performance metrics
            metrics_path = os.path.join(os.path.dirname(self.config.trained_model_file_path), 'model_metrics.json')
            
            import json
            with open(metrics_path, 'w') as f:
                json.dump({
                    'best_model_name': best_model_name,
                    'final_train_metrics': final_train_metrics,
                    'final_test_metrics': final_test_metrics,
                    'all_models_performance': {
                        name: {
                            'train_metrics': perf['train_metrics'],
                            'test_metrics': perf['test_metrics']
                        } for name, perf in model_performance.items()
                    }
                }, f, indent=2)
            
            logger.info("Model trainer completed successfully")
            
            return final_test_metrics['R2_Score']
            
        except Exception as e:
            logger.error(f"Error in model trainer: {str(e)}")
            raise e
