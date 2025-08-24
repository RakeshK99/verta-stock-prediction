#!/usr/bin/env python3
"""
Script to engineer features for the Verta project.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.feature_engineering import FeatureEngineer
from src.config import config
from loguru import logger


def main():
    """Main function for feature engineering."""
    logger.info("Starting feature engineering process")
    
    try:
        # Initialize feature engineer
        engineer = FeatureEngineer()
        
        # Engineer features
        logger.info("Engineering features from cleaned data")
        df = engineer.engineer_features()
        
        if not df.empty:
            logger.info(f"Feature matrix shape: {df.shape}")
            logger.info(f"Number of features: {len(df.columns)}")
            logger.info(f"Symbols: {df['symbol'].nunique()}")
            logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
            
            # Create feature summary
            summary = engineer.create_feature_summary(df)
            logger.info("Feature summary:")
            logger.info(f"  Total features: {summary['total_features']}")
            logger.info(f"  Feature categories: {summary['feature_categories']}")
            
            logger.info("Feature engineering completed successfully!")
            return 0
        else:
            logger.error("Feature engineering failed - no features generated")
            return 1
            
    except Exception as e:
        logger.error(f"Error during feature engineering: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
