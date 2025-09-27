import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import joblib
from supply_chain_risk_prediction.logging import logger
from supply_chain_risk_prediction.entity.config_entity import ModelTrainerConfig
from supply_chain_risk_prediction.utils.common import save_bin, create_directories


class ModelTrainer:
    """Enhanced model trainer component for supply chain risk prediction with advanced models"""
    
    def __init__(self, config: ModelTrainerConfig):
        self.config = config
        # Enhanced model suite with advanced algorithms
        self.models = {
            # Traditional Models (improved)
            'RandomForest': RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=8,
                min_samples_split=5,
                random_state=42
            ),
            'LinearRegression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0, random_state=42),
            'Lasso': Lasso(alpha=0.1, random_state=42),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
            
            # Advanced Gradient Boosting Models
            'XGBoost': xgb.XGBRegressor(
                n_estimators=300,
                learning_rate=0.1,
                max_depth=8,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            ),
            'LightGBM': lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.1,
                max_depth=8,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            )
        }
    
    def evaluate_model(self, y_true, y_pred):
        """Evaluate model performance with comprehensive metrics"""
        try:
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            # Additional metrics
            mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1))) * 100
            
            return {
                'RMSE': rmse,
                'MAE': mae,
                'R2_Score': r2,
                'MAPE': mape
            }
        except Exception as e:
            logger.error(f"Error evaluating model: {str(e)}")
            raise e
    
    def cross_validate_model(self, model, X, y, cv_folds=5):
        """Perform cross-validation for more robust evaluation"""
        try:
            kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X, y, cv=kfold, scoring='r2', n_jobs=-1)
            
            return {
                'cv_mean_r2': cv_scores.mean(),
                'cv_std_r2': cv_scores.std(),
                'cv_scores': cv_scores
            }
        except Exception as e:
            logger.warning(f"Cross-validation failed: {str(e)}")
            return {'cv_mean_r2': 0, 'cv_std_r2': 0, 'cv_scores': []}
    
    def create_ensemble_models(self, base_models):
        """Create ensemble models from base models"""
        try:
            # Select top 3 performing models for ensemble
            top_models = list(base_models.items())[:3]
            
            # Voting Regressor (average predictions)
            voting_regressor = VotingRegressor([
                (name, model) for name, model in top_models
            ])
            
            # Stacking Regressor (meta-model learns to combine predictions)
            stacking_regressor = StackingRegressor(
                estimators=top_models,
                final_estimator=Ridge(alpha=1.0),
                cv=5,
                n_jobs=-1
            )
            
            return {
                'VotingRegressor': voting_regressor,
                'StackingRegressor': stacking_regressor
            }
        except Exception as e:
            logger.error(f"Error creating ensemble models: {str(e)}")
            return {}
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """Enhanced model training with cross-validation and ensemble methods"""
        try:
            logger.info("="*60)
            logger.info("ENHANCED MODEL TRAINING STARTED")
            logger.info("="*60)
            
            model_performance = {}
            trained_models = {}
            
            # Phase 1: Train individual models
            logger.info("Phase 1: Training individual models with cross-validation")
            
            for model_name, model in self.models.items():
                logger.info(f"Training {model_name}")
                
                try:
                    # Cross-validation before training
                    cv_results = self.cross_validate_model(model, X_train, y_train)
                    
                    # Train the model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_train_pred = model.predict(X_train)
                    y_test_pred = model.predict(X_test)
                    
                    # Evaluate performance
                    train_metrics = self.evaluate_model(y_train, y_train_pred)
                    test_metrics = self.evaluate_model(y_test, y_test_pred)
                    
                    # Store performance
                    model_performance[model_name] = {
                        'train_metrics': train_metrics,
                        'test_metrics': test_metrics,
                        'cv_results': cv_results,
                        'model': model,
                        'final_score': test_metrics['R2_Score']  # Primary scoring metric
                    }
                    
                    trained_models[model_name] = model
                    
                    logger.info(f"{model_name} - CV R2: {cv_results['cv_mean_r2']:.4f} ± {cv_results['cv_std_r2']:.4f}")
                    logger.info(f"{model_name} - Test R2: {test_metrics['R2_Score']:.4f}, RMSE: {test_metrics['RMSE']:.4f}")
                    
                except Exception as e:
                    logger.warning(f"Failed to train {model_name}: {str(e)}")
                    continue
            
            # Phase 2: Create and train ensemble models
            logger.info("\nPhase 2: Creating ensemble models")
            
            # Sort models by test R2 score (descending)
            sorted_models = sorted(
                [(name, perf['model']) for name, perf in model_performance.items()],
                key=lambda x: model_performance[x[0]]['final_score'],
                reverse=True
            )
            
            if len(sorted_models) >= 3:
                ensemble_models = self.create_ensemble_models(sorted_models[:3])
                
                for ensemble_name, ensemble_model in ensemble_models.items():
                    logger.info(f"Training {ensemble_name}")
                    
                    try:
                        # Train ensemble
                        ensemble_model.fit(X_train, y_train)
                        
                        # Evaluate ensemble
                        y_train_pred = ensemble_model.predict(X_train)
                        y_test_pred = ensemble_model.predict(X_test)
                        
                        train_metrics = self.evaluate_model(y_train, y_train_pred)
                        test_metrics = self.evaluate_model(y_test, y_test_pred)
                        cv_results = self.cross_validate_model(ensemble_model, X_train, y_train)
                        
                        model_performance[ensemble_name] = {
                            'train_metrics': train_metrics,
                            'test_metrics': test_metrics,
                            'cv_results': cv_results,
                            'model': ensemble_model,
                            'final_score': test_metrics['R2_Score']
                        }
                        
                        trained_models[ensemble_name] = ensemble_model
                        
                        logger.info(f"{ensemble_name} - CV R2: {cv_results['cv_mean_r2']:.4f} ± {cv_results['cv_std_r2']:.4f}")
                        logger.info(f"{ensemble_name} - Test R2: {test_metrics['R2_Score']:.4f}, RMSE: {test_metrics['RMSE']:.4f}")
                        
                    except Exception as e:
                        logger.warning(f"Failed to train {ensemble_name}: {str(e)}")
                        continue
            
            # Phase 3: Select best model
            logger.info("\nPhase 3: Model selection and final evaluation")
            
            if not model_performance:
                raise Exception("No models were successfully trained")
            
            # Select best model based on test R2 score
            best_model_name = max(model_performance.keys(), 
                                key=lambda k: model_performance[k]['final_score'])
            
            best_model = model_performance[best_model_name]['model']
            best_performance = model_performance[best_model_name]
            
            logger.info("="*60)
            logger.info("FINAL MODEL SELECTION RESULTS")
            logger.info("="*60)
            
            # Display top 3 models
            top_models = sorted(model_performance.items(), 
                              key=lambda x: x[1]['final_score'], reverse=True)[:3]
            
            for i, (name, perf) in enumerate(top_models, 1):
                logger.info(f"Rank {i}: {name}")
                logger.info(f"  Test R2: {perf['test_metrics']['R2_Score']:.4f}")
                logger.info(f"  Test RMSE: {perf['test_metrics']['RMSE']:.4f}")
                logger.info(f"  CV R2: {perf['cv_results']['cv_mean_r2']:.4f} ± {perf['cv_results']['cv_std_r2']:.4f}")
            
            logger.info(f"\n🏆 BEST MODEL: {best_model_name}")
            logger.info(f"Final Test R2 Score: {best_performance['test_metrics']['R2_Score']:.4f}")
            logger.info(f"Final Test RMSE: {best_performance['test_metrics']['RMSE']:.4f}")
            logger.info("="*60)
            
            return best_model, model_performance, best_model_name
            
        except Exception as e:
            logger.error(f"Error in enhanced model training: {str(e)}")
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
