#!/usr/bin/env python3
"""
Script to train models for the Verta project.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.modeling import StockPredictor
from src.config import config
from loguru import logger


def main():
    """Main function for model training."""
    logger.info("Starting model training process")
    
    try:
        # Initialize predictor
        predictor = StockPredictor()
        
        # Train models
        logger.info("Training classification and regression models")
        results = predictor.train_models()
        
        if results:
            logger.info("Model training completed successfully!")
            
            # Log classification results
            logger.info("Classification model results:")
            for metric, value in results['classification']['metrics'].items():
                logger.info(f"  {metric}: {value:.4f}")
            
            # Log regression results
            logger.info("Regression model results:")
            for metric, value in results['regression']['metrics'].items():
                logger.info(f"  {metric}: {value:.4f}")
            
            # Log feature importance (top 10)
            if results['classification']['feature_importance']:
                logger.info("Top 10 classification features:")
                for i, (feature, importance) in enumerate(list(results['classification']['feature_importance'].items())[:10]):
                    logger.info(f"  {i+1}. {feature}: {importance:.4f}")
            
            if results['regression']['feature_importance']:
                logger.info("Top 10 regression features:")
                for i, (feature, importance) in enumerate(list(results['regression']['feature_importance'].items())[:10]):
                    logger.info(f"  {i+1}. {feature}: {importance:.4f}")
            
            return 0
        else:
            logger.error("Model training failed - no results generated")
            return 1
            
    except Exception as e:
        logger.error(f"Error during model training: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
