"""
Modeling module for training classification and regression models.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import xgboost as xgb
from typing import Dict, List, Tuple, Any, Optional
from loguru import logger
import os
import joblib

from .config import config
from .utils_io import load_parquet, save_joblib, save_json


class StockPredictor:
    """Train and evaluate stock prediction models."""
    
    def __init__(self):
        """Initialize stock predictor."""
        self.config = config.models
        self.data_config = config.data
        self.metrics_config = config.metrics
        
        # Initialize models
        self.classifier = None
        self.regressor = None
        self.scaler = StandardScaler()
        
        # Model results
        self.classification_results = {}
        self.regression_results = {}
    
    def load_feature_matrix(self, filepath: str = None) -> pd.DataFrame:
        """
        Load feature matrix from file.
        
        Args:
            filepath: Path to feature matrix file
            
        Returns:
            DataFrame with features and targets
        """
        if filepath is None:
            filepath = os.path.join(self.data_config.features_dir, "feature_matrix.parquet")
        
        if not os.path.exists(filepath):
            logger.error(f"Feature matrix file not found: {filepath}")
            return pd.DataFrame()
        
        df = load_parquet(filepath)
        logger.info(f"Loaded feature matrix: {df.shape}")
        return df
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for modeling.
        
        Args:
            df: Feature matrix DataFrame
            
        Returns:
            Tuple of (features, classification_target, regression_target)
        """
        logger.info("Preparing data for modeling")
        
        # Remove rows with missing targets
        df = df.dropna(subset=['target_direction', 'target_return'])
        
        # Define feature columns (exclude metadata and target columns)
        exclude_columns = ['date', 'symbol', 'target_direction', 'target_return', 
                          'target_direction_5d', 'target_return_5d']
        
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # Prepare features and targets
        X = df[feature_columns].copy()
        y_class = df['target_direction']
        y_reg = df['target_return']
        
        # Handle infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.mean())
        
        logger.info(f"Prepared data: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Classification target distribution: {y_class.value_counts().to_dict()}")
        logger.info(f"Regression target stats: mean={y_reg.mean():.4f}, std={y_reg.std():.4f}")
        
        return X, y_class, y_reg
    
    def create_model_pipeline(self, model_type: str = 'classifier') -> Any:
        """
        Create model pipeline based on configuration.
        
        Args:
            model_type: 'classifier' or 'regressor'
            
        Returns:
            Model pipeline
        """
        if model_type == 'classifier':
            model_config = self.config.classifier
        else:
            model_config = self.config.regressor
        
        model_name = model_config['type']
        
        if model_name == 'RandomForest':
            if model_type == 'classifier':
                model = RandomForestClassifier(**model_config['params'])
            else:
                model = RandomForestRegressor(**model_config['params'])
        
        elif model_name == 'XGBoost':
            if model_type == 'classifier':
                model = xgb.XGBClassifier(**model_config['params'])
            else:
                model = xgb.XGBRegressor(**model_config['params'])
        
        elif model_name == 'LogisticRegression':
            model = LogisticRegression(**model_config['params'])
        
        elif model_name == 'LinearRegression':
            model = LinearRegression(**model_config['params'])
        
        else:
            raise ValueError(f"Unknown model type: {model_name}")
        
        # Create pipeline with scaling
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        
        return pipeline
    
    def train_classifier(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train classification model.
        
        Args:
            X: Feature matrix
            y: Classification target
            
        Returns:
            Dictionary with training results
        """
        logger.info("Training classification model")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=1-self.config.train_test_split, 
            random_state=self.config.random_state, stratify=y
        )
        
        # Create and train model
        self.classifier = self.create_model_pipeline('classifier')
        self.classifier.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.classifier.predict(X_test)
        y_pred_proba = self.classifier.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Cross-validation
        cv_scores = cross_val_score(self.classifier, X, y, cv=5, scoring='accuracy')
        metrics['cv_accuracy_mean'] = cv_scores.mean()
        metrics['cv_accuracy_std'] = cv_scores.std()
        
        # Store results
        self.classification_results = {
            'metrics': metrics,
            'test_predictions': y_pred,
            'test_probabilities': y_pred_proba,
            'test_targets': y_test,
            'feature_importance': self._get_feature_importance(self.classifier, X.columns)
        }
        
        logger.info("Classification model training completed")
        logger.info(f"Test accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"CV accuracy: {metrics['cv_accuracy_mean']:.4f} (+/- {metrics['cv_accuracy_std']*2:.4f})")
        
        return self.classification_results
    
    def train_regressor(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train regression model.
        
        Args:
            X: Feature matrix
            y: Regression target
            
        Returns:
            Dictionary with training results
        """
        logger.info("Training regression model")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=1-self.config.train_test_split, 
            random_state=self.config.random_state
        )
        
        # Create and train model
        self.regressor = self.create_model_pipeline('regressor')
        self.regressor.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.regressor.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }
        
        # Cross-validation
        cv_scores = cross_val_score(self.regressor, X, y, cv=5, scoring='r2')
        metrics['cv_r2_mean'] = cv_scores.mean()
        metrics['cv_r2_std'] = cv_scores.std()
        
        # Store results
        self.regression_results = {
            'metrics': metrics,
            'test_predictions': y_pred,
            'test_targets': y_test,
            'feature_importance': self._get_feature_importance(self.regressor, X.columns)
        }
        
        logger.info("Regression model training completed")
        logger.info(f"Test R²: {metrics['r2']:.4f}")
        logger.info(f"Test RMSE: {metrics['rmse']:.4f}")
        logger.info(f"CV R²: {metrics['cv_r2_mean']:.4f} (+/- {metrics['cv_r2_std']*2:.4f})")
        
        return self.regression_results
    
    def _get_feature_importance(self, model: Any, feature_names: List[str]) -> Dict[str, float]:
        """Extract feature importance from trained model."""
        try:
            # Get feature importance from the model step in pipeline
            if hasattr(model, 'named_steps') and 'model' in model.named_steps:
                model_step = model.named_steps['model']
            else:
                model_step = model
            
            if hasattr(model_step, 'feature_importances_'):
                importance = model_step.feature_importances_
            elif hasattr(model_step, 'coef_'):
                importance = np.abs(model_step.coef_[0])
            else:
                return {}
            
            # Create feature importance dictionary
            feature_importance = dict(zip(feature_names, importance))
            
            # Sort by importance
            feature_importance = dict(sorted(feature_importance.items(), 
                                           key=lambda x: x[1], reverse=True))
            
            return feature_importance
            
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")
            return {}
    
    def save_models(self) -> None:
        """Save trained models to disk."""
        if self.classifier is not None:
            classifier_path = config.get_model_path('classifier')
            save_joblib(self.classifier, classifier_path)
            logger.info(f"Saved classifier to {classifier_path}")
        
        if self.regressor is not None:
            regressor_path = config.get_model_path('regressor')
            save_joblib(self.regressor, regressor_path)
            logger.info(f"Saved regressor to {regressor_path}")
    
    def save_results(self) -> None:
        """Save model results to disk."""
        results = {
            'classification': self.classification_results,
            'regression': self.regression_results,
            'model_config': {
                'classifier': self.config.classifier,
                'regressor': self.config.regressor
            }
        }
        
        # Remove large arrays from results for JSON serialization
        if 'classification' in results and 'test_predictions' in results['classification']:
            del results['classification']['test_predictions']
            del results['classification']['test_probabilities']
            del results['classification']['test_targets']
        
        if 'regression' in results and 'test_predictions' in results['regression']:
            del results['regression']['test_predictions']
            del results['regression']['test_targets']
        
        results_path = os.path.join('models', 'model_results.json')
        save_json(results, results_path)
        logger.info(f"Saved model results to {results_path}")
    
    def load_models(self) -> None:
        """Load trained models from disk."""
        try:
            classifier_path = config.get_model_path('classifier')
            if os.path.exists(classifier_path):
                self.classifier = joblib.load(classifier_path)
                logger.info(f"Loaded classifier from {classifier_path}")
            
            regressor_path = config.get_model_path('regressor')
            if os.path.exists(regressor_path):
                self.regressor = joblib.load(regressor_path)
                logger.info(f"Loaded regressor from {regressor_path}")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
    
    def predict(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Make predictions using trained models.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with predictions
        """
        predictions = {}
        
        if self.classifier is not None:
            predictions['direction'] = self.classifier.predict(X)
            predictions['direction_proba'] = self.classifier.predict_proba(X)[:, 1]
        
        if self.regressor is not None:
            predictions['return'] = self.regressor.predict(X)
        
        return predictions
    
    def train_models(self, input_file: str = None) -> Dict[str, Any]:
        """
        Complete model training pipeline.
        
        Args:
            input_file: Path to feature matrix file (optional)
            
        Returns:
            Dictionary with training results
        """
        # Load feature matrix
        df = self.load_feature_matrix(input_file)
        
        if df.empty:
            logger.error("No data to train models on")
            return {}
        
        # Prepare data
        X, y_class, y_reg = self.prepare_data(df)
        
        # Train models
        classification_results = self.train_classifier(X, y_class)
        regression_results = self.train_regressor(X, y_reg)
        
        # Save models and results
        self.save_models()
        self.save_results()
        
        logger.info("Model training completed successfully!")
        
        return {
            'classification': classification_results,
            'regression': regression_results
        }


def main():
    """Main function for model training."""
    predictor = StockPredictor()
    results = predictor.train_models()
    
    if results:
        logger.info("Model training completed successfully!")
        logger.info("Classification metrics:")
        for metric, value in results['classification']['metrics'].items():
            logger.info(f"  {metric}: {value:.4f}")
        
        logger.info("Regression metrics:")
        for metric, value in results['regression']['metrics'].items():
            logger.info(f"  {metric}: {value:.4f}")
    else:
        logger.error("Model training failed!")


if __name__ == "__main__":
    main()
