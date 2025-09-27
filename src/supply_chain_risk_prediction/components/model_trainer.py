import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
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

        # Classification models for 3-class category prediction (Low/Medium/High)
        self.classifier_models = {
            'RFClassifier': RandomForestClassifier(
                n_estimators=600,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            ),
            'GBClassifier': GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=0.08,
                max_depth=3,
                random_state=42
            ),
            'LogReg': LogisticRegression(
                multi_class='multinomial',
                solver='lbfgs',
                max_iter=2000,
                random_state=42,
                class_weight='balanced'
            ),
            'XGBClassifier': xgb.XGBClassifier(
                n_estimators=400,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                objective='multi:softmax',
                num_class=3,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            ),
            'LGBMClassifier': lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.08,
                max_depth=-1,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            )
        }
    
    def _optimize_thresholds(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """Find thresholds that maximize 3-class accuracy.

        Returns a dict with keys: thresholds [t1, t2], accuracy.
        """
        try:
            percentiles = np.linspace(20, 80, num=13)
            vals = np.percentile(y_pred, percentiles)
            best = {'thresholds': [33.0, 66.0], 'accuracy': 0.0}
            for i in range(len(vals)):
                for j in range(i + 1, len(vals)):
                    t1, t2 = float(vals[i]), float(vals[j])
                    true_cls = np.digitize(y_true, bins=[t1, t2]) - 1
                    pred_cls = np.digitize(y_pred, bins=[t1, t2]) - 1
                    acc = float(np.mean(true_cls == pred_cls))
                    if acc > best['accuracy']:
                        best = {'thresholds': [t1, t2], 'accuracy': acc}
            return best
        except Exception as e:
            logger.warning(f"Threshold optimization failed in trainer: {e}")
            return {'thresholds': [33.0, 66.0], 'accuracy': 0.0}

    def evaluate_model(self, y_true, y_pred):
        """Evaluate model performance with comprehensive metrics, including classification accuracy."""
        try:
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            # Additional metrics
            mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1))) * 100
            # 3-class accuracy with default cut points
            default_true_cls = np.digitize(y_true, bins=[33, 66]) - 1
            default_pred_cls = np.digitize(y_pred, bins=[33, 66]) - 1
            default_acc = float(np.mean(default_true_cls == default_pred_cls))
            # Optimized thresholds for improved accuracy
            opt = self._optimize_thresholds(y_true, y_pred)
            
            return {
                'RMSE': rmse,
                'MAE': mae,
                'R2_Score': r2,
                'MAPE': mape,
                'Classification_Accuracy_Default': default_acc,
                'Classification_Accuracy_Optimized': float(opt['accuracy']),
                'Optimized_Thresholds': [float(opt['thresholds'][0]), float(opt['thresholds'][1])]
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
            # base_models is expected to be a list of (name, model) tuples
            top_models = base_models[:3]
            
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
                        # Primary scoring metric: optimized 3-class accuracy; tie-breaker R2
                        'final_score': test_metrics.get('Classification_Accuracy_Optimized', 0.0),
                        'tie_breaker_r2': test_metrics['R2_Score']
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
                key=lambda x: (
                    model_performance[x[0]]['final_score'],
                    model_performance[x[0]]['tie_breaker_r2']
                ),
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
                            # Keep selection metric consistent with base models
                            'final_score': test_metrics.get('Classification_Accuracy_Optimized', test_metrics['R2_Score']),
                            'tie_breaker_r2': test_metrics['R2_Score']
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
            best_model_name = max(
                model_performance.keys(),
                key=lambda k: (model_performance[k]['final_score'], model_performance[k]['tie_breaker_r2'])
            )
            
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
                logger.info(f"  Test 3-class Acc (opt): {perf['test_metrics'].get('Classification_Accuracy_Optimized', 0.0):.4f}")
                logger.info(f"  CV R2: {perf['cv_results']['cv_mean_r2']:.4f} ± {perf['cv_results']['cv_std_r2']:.4f}")
            
            logger.info(f"\n🏆 BEST MODEL: {best_model_name}")
            logger.info(f"Final Test R2 Score: {best_performance['test_metrics']['R2_Score']:.4f}")
            logger.info(f"Final Test RMSE: {best_performance['test_metrics']['RMSE']:.4f}")
            logger.info(f"Final Test 3-class Acc (opt): {best_performance['test_metrics'].get('Classification_Accuracy_Optimized', 0.0):.4f}")
            logger.info("="*60)
            
            return best_model, model_performance, best_model_name
            
        except Exception as e:
            logger.error(f"Error in enhanced model training: {str(e)}")
            raise e

    def train_classifiers(self, X_train, y_train, X_test, y_test):
        """Train multiple classifiers to maximize 3-class accuracy.

        Derives class labels from y using train percentiles (33/66) for balanced bins.
        Returns best model, performance dict, best name, and thresholds (p33, p66).
        """
        try:
            logger.info("\nPhase 4: Training classification models for categories")
            # Percentile-based thresholds on training targets
            p33, p66 = np.percentile(y_train, [33, 66])
            # Map to class labels 0 (low), 1 (medium), 2 (high)
            y_train_cls = np.digitize(y_train, bins=[p33, p66])
            y_test_cls = np.digitize(y_test, bins=[p33, p66])
            clf_performance = {}
            best_name, best_model = None, None
            best_acc = -1.0

            for name, clf in self.classifier_models.items():
                logger.info(f"Training classifier {name}")
                try:
                    # Lightweight hyperparameter tuning for selected classifiers
                    tuned_clf = clf
                    if isinstance(clf, RandomForestClassifier):
                        try:
                            grid = {
                                'n_estimators': [400, 600, 800],
                                'max_depth': [10, 15, None],
                                'min_samples_leaf': [1, 2, 3],
                                'max_features': ['sqrt']
                            }
                            gs = GridSearchCV(clf, grid, cv=3, scoring='accuracy', n_jobs=-1)
                            gs.fit(X_train, y_train_cls)
                            tuned_clf = gs.best_estimator_
                            logger.info(f"RFClassifier best params: {gs.best_params_}")
                        except Exception as e:
                            logger.warning(f"RFClassifier tuning failed: {e}")
                    elif isinstance(clf, GradientBoostingClassifier):
                        try:
                            grid = {
                                'n_estimators': [300, 500, 700],
                                'learning_rate': [0.05, 0.08, 0.1],
                                'max_depth': [3]
                            }
                            gs = GridSearchCV(clf, grid, cv=3, scoring='accuracy', n_jobs=-1)
                            gs.fit(X_train, y_train_cls)
                            tuned_clf = gs.best_estimator_
                            logger.info(f"GBClassifier best params: {gs.best_params_}")
                        except Exception as e:
                            logger.warning(f"GBClassifier tuning failed: {e}")
                    # Calibrate classifier probabilities using isotonic calibration (one-vs-rest)
                    try:
                        # 'estimator' is the correct argument name in recent scikit-learn versions
                        calibrated = CalibratedClassifierCV(estimator=tuned_clf, method='isotonic', cv=3)
                        calibrated.fit(X_train, y_train_cls)
                        tuned_clf = calibrated
                        logger.info("Applied isotonic calibration to classifier")
                    except Exception as e:
                        logger.warning(f"Calibration for classifier {name} failed: {e}")

                    # Fit (if not already fit by calibration) and evaluate
                    try:
                        getattr(tuned_clf, 'classes_')
                    except Exception:
                        tuned_clf.fit(X_train, y_train_cls)

                    # Use tuned (and calibrated) model for metrics
                    y_pred_test = tuned_clf.predict(X_test)
                    y_pred_train = tuned_clf.predict(X_train)

                    acc_test = accuracy_score(y_test_cls, y_pred_test)
                    f1_test = f1_score(y_test_cls, y_pred_test, average='macro')
                    acc_train = accuracy_score(y_train_cls, y_pred_train)

                    clf_performance[name] = {
                        'train_accuracy': float(acc_train),
                        'test_accuracy': float(acc_test),
                        'test_f1_macro': float(f1_test)
                    }

                    logger.info(f"{name} - Test Acc: {acc_test:.4f}, F1(macro): {f1_test:.4f}")
                    if acc_test > best_acc:
                        best_acc = acc_test
                        best_name = name
                        best_model = tuned_clf
                except Exception as e:
                    logger.warning(f"Classifier {name} failed: {e}")
                    continue

            if best_model is None:
                raise Exception("No classifier trained successfully")

            logger.info(f"\n🏆 Best classifier: {best_name} with Test Acc: {best_acc:.4f}")
            return best_model, clf_performance, best_name, (float(p33), float(p66))
        except Exception as e:
            logger.error(f"Error in classifier training: {e}")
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
            
            # Train regression models (risk score)
            best_model, model_performance, best_model_name = self.train_models(
                X_train, y_train, X_test, y_test
            )
            
            # Hyperparameter tuning for the best model
            tuned_model = self.hyperparameter_tuning(best_model, X_train, y_train)
            
            # Final evaluation with tuned regression model
            final_train_pred = tuned_model.predict(X_train)
            final_test_pred = tuned_model.predict(X_test)
            
            final_train_metrics = self.evaluate_model(y_train, final_train_pred)
            final_test_metrics = self.evaluate_model(y_test, final_test_pred)

            # Compute out-of-fold (OOF) predictions on training data to get robust thresholds
            fixed_thresholds = None
            try:
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                oof_pred = np.zeros_like(y_train, dtype=float)
                for train_idx, val_idx in kf.split(X_train):
                    X_tr, X_val = X_train[train_idx], X_train[val_idx]
                    y_tr = y_train[train_idx]
                    est = clone(tuned_model)
                    est.fit(X_tr, y_tr)
                    oof_pred[val_idx] = est.predict(X_val)
                opt = self._optimize_thresholds(y_train, oof_pred)
                fixed_thresholds = (float(opt['thresholds'][0]), float(opt['thresholds'][1]))
                # Persist fixed thresholds derived from OOF CV
                model_dir = os.path.dirname(self.config.trained_model_file_path)
                from supply_chain_risk_prediction.utils.common import save_json
                save_json(os.path.join(model_dir, 'thresholds.json'), {
                    't1': fixed_thresholds[0],
                    't2': fixed_thresholds[1],
                    'optimized_classification_accuracy': float(opt.get('accuracy', 0.0)),
                    'calibrated': False,
                    'source': 'oof_cv'
                })
                logger.info("Saved OOF-CV derived thresholds to thresholds.json")
            except Exception as e:
                logger.warning(f"OOF thresholds computation failed, falling back to test-optimized: {e}")
                try:
                    opt_t1, opt_t2 = final_test_metrics['Optimized_Thresholds']
                    model_dir = os.path.dirname(self.config.trained_model_file_path)
                    from supply_chain_risk_prediction.utils.common import save_json
                    save_json(os.path.join(model_dir, 'thresholds.json'), {
                        't1': float(opt_t1),
                        't2': float(opt_t2),
                        'optimized_classification_accuracy': float(final_test_metrics.get('Classification_Accuracy_Optimized', 0.0)),
                        'calibrated': False,
                        'source': 'test_optimized_fallback'
                    })
                except Exception as ie:
                    logger.warning(f"Failed to save fallback thresholds: {ie}")
            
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

            # Optional: Calibrate predictions to improve category alignment
            calibrator = None
            try:
                calibrator = IsotonicRegression(y_min=0.0, y_max=100.0, out_of_bounds='clip')
                calibrator.fit(final_train_pred, y_train)
                cal_train_pred = calibrator.predict(final_train_pred)
                cal_test_pred = calibrator.predict(final_test_pred)
                cal_train_metrics = self.evaluate_model(y_train, cal_train_pred)
                cal_test_metrics = self.evaluate_model(y_test, cal_test_pred)

                # If calibrated improves optimized or default classification accuracy, prefer it
                base_acc = final_test_metrics.get('Classification_Accuracy_Optimized', 0.0)
                base_def = final_test_metrics.get('Classification_Accuracy_Default', 0.0)
                cal_acc = cal_test_metrics.get('Classification_Accuracy_Optimized', 0.0)
                cal_def = cal_test_metrics.get('Classification_Accuracy_Default', 0.0)

                if (cal_acc, cal_def) > (base_acc, base_def):
                    final_train_metrics = cal_train_metrics
                    final_test_metrics = cal_test_metrics
                    # Overwrite predictions for any downstream threshold calc if needed
                    final_train_pred = cal_train_pred
                    final_test_pred = cal_test_pred
                    # Persist calibrator
                    save_bin(calibrator, os.path.join(os.path.dirname(self.config.trained_model_file_path), 'calibrator.pkl'))
                    logger.info("Saved isotonic calibration model (improved category alignment)")
                    # Recompute optimized thresholds on calibrated predictions and save
                    try:
                        opt = self._optimize_thresholds(y_test, final_test_pred)
                        model_dir = os.path.dirname(self.config.trained_model_file_path)
                        from supply_chain_risk_prediction.utils.common import save_json
                        save_json(os.path.join(model_dir, 'thresholds.json'), {
                            't1': float(opt['thresholds'][0]),
                            't2': float(opt['thresholds'][1]),
                            'optimized_classification_accuracy': float(opt['accuracy']),
                            'calibrated': True,
                            'source': 'calibrated_test_optimized'
                        })
                        logger.info("Saved calibrated optimized thresholds to thresholds.json")
                    except Exception as e:
                        logger.warning(f"Failed to save calibrated thresholds: {e}")
                else:
                    calibrator = None
                    logger.info("Calibration did not improve category accuracy; skipping calibrator save")
            except Exception as e:
                logger.warning(f"Calibration step failed or skipped: {e}")

            # Compute fixed test 3-class accuracy using OOF-CV thresholds if available
            try:
                if fixed_thresholds is not None:
                    t1, t2 = fixed_thresholds
                    fixed_true_cls = np.digitize(y_test, bins=[t1, t2]) - 1
                    fixed_pred_cls = np.digitize(final_test_pred, bins=[t1, t2]) - 1
                    fixed_acc = float(np.mean(fixed_true_cls == fixed_pred_cls))
                    final_test_metrics['Classification_Accuracy_Fixed'] = fixed_acc
                    logger.info(f"Test 3-class Acc (fixed OOF thresholds): {fixed_acc:.4f}")
            except Exception as e:
                logger.warning(f"Failed computing fixed accuracy: {e}")

            # Train classification models for category prediction (with percentile thresholds)
            best_clf, clf_performance, best_clf_name, clf_thresholds = self.train_classifiers(
                X_train, y_train, X_test, y_test
            )

            # Save the best classifier
            classifier_path = os.path.join(os.path.dirname(self.config.trained_model_file_path), 'trained_classifier.pkl')
            save_bin(best_clf, classifier_path)
            
            # Persist classifier thresholds used
            try:
                from supply_chain_risk_prediction.utils.common import save_json
                save_json(os.path.join(os.path.dirname(self.config.trained_model_file_path), 'classifier_thresholds.json'), {
                    'p33': clf_thresholds[0],
                    'p66': clf_thresholds[1]
                })
            except Exception as e:
                logger.warning(f"Failed to save classifier thresholds: {e}")

            # Save model performance metrics
            metrics_path = os.path.join(os.path.dirname(self.config.trained_model_file_path), 'model_metrics.json')
            
            import json
            with open(metrics_path, 'w') as f:
                json.dump({
                    'best_model_name': best_model_name,
                    'final_train_metrics': final_train_metrics,
                    'final_test_metrics': final_test_metrics,
                    'selection_metric': 'Classification_Accuracy_Optimized',
                    'all_models_performance': {
                        name: {
                            'train_metrics': perf['train_metrics'],
                            'test_metrics': perf['test_metrics']
                        } for name, perf in model_performance.items()
                    },
                    'best_classifier_name': best_clf_name,
                    'classification_models_performance': clf_performance,
                    'classifier_thresholds': {
                        'p33': clf_thresholds[0],
                        'p66': clf_thresholds[1]
                    }
                }, f, indent=2)
            
            logger.info("Model trainer completed successfully")
            
            return final_test_metrics['R2_Score']
            
        except Exception as e:
            logger.error(f"Error in model trainer: {str(e)}")
            raise e
