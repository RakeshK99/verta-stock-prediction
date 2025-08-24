#!/usr/bin/env python3
"""
Script to evaluate trained models for the Verta project.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.modeling import StockPredictor
from src.config import config
from loguru import logger
import json


def main():
    """Main function for model evaluation."""
    logger.info("Starting model evaluation process")
    
    try:
        # Initialize predictor and load models
        predictor = StockPredictor()
        predictor.load_models()
        
        if predictor.classifier is None or predictor.regressor is None:
            logger.error("Models not found. Please train models first.")
            return 1
        
        # Load model results
        results_file = os.path.join('models', 'model_results.json')
        if os.path.exists(results_file):
            with open(results_file, 'r') as f:
                results = json.load(f)
            
            logger.info("Model evaluation results:")
            logger.info("=" * 50)
            
            # Classification results
            if 'classification' in results and 'metrics' in results['classification']:
                logger.info("CLASSIFICATION MODEL:")
                logger.info("-" * 30)
                for metric, value in results['classification']['metrics'].items():
                    logger.info(f"  {metric}: {value:.4f}")
            
            # Regression results
            if 'regression' in results and 'metrics' in results['regression']:
                logger.info("\nREGRESSION MODEL:")
                logger.info("-" * 30)
                for metric, value in results['regression']['metrics'].items():
                    logger.info(f"  {metric}: {value:.4f}")
            
            # Model configuration
            if 'model_config' in results:
                logger.info("\nMODEL CONFIGURATION:")
                logger.info("-" * 30)
                logger.info(f"  Classifier: {results['model_config']['classifier']['type']}")
                logger.info(f"  Regressor: {results['model_config']['regressor']['type']}")
            
            # Feature importance
            if 'classification' in results and 'feature_importance' in results['classification']:
                logger.info("\nTOP 10 CLASSIFICATION FEATURES:")
                logger.info("-" * 30)
                feature_importance = results['classification']['feature_importance']
                for i, (feature, importance) in enumerate(list(feature_importance.items())[:10]):
                    logger.info(f"  {i+1:2d}. {feature}: {importance:.4f}")
            
            if 'regression' in results and 'feature_importance' in results['regression']:
                logger.info("\nTOP 10 REGRESSION FEATURES:")
                logger.info("-" * 30)
                feature_importance = results['regression']['feature_importance']
                for i, (feature, importance) in enumerate(list(feature_importance.items())[:10]):
                    logger.info(f"  {i+1:2d}. {feature}: {importance:.4f}")
            
            logger.info("\nModel evaluation completed successfully!")
            return 0
        else:
            logger.error("Model results file not found. Please train models first.")
            return 1
            
    except Exception as e:
        logger.error(f"Error during model evaluation: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
