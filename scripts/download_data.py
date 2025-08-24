#!/usr/bin/env python3
"""
Script to download stock data for the Verta project.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data_download import DataDownloader
from src.config import config
from loguru import logger


def main():
    """Main function for data download."""
    logger.info("Starting data download process")
    
    try:
        # Initialize downloader
        downloader = DataDownloader()
        
        # Download data for configured symbols
        logger.info(f"Downloading data for symbols: {config.data.symbols}")
        combined_df = downloader.download_and_combine()
        
        if not combined_df.empty:
            # Validate data quality
            validation_results = downloader.validate_data_quality(combined_df)
            logger.info("Data validation results:")
            for key, value in validation_results.items():
                logger.info(f"  {key}: {value}")
            
            # Create summary
            summary = downloader.create_data_summary(combined_df)
            logger.info("Data summary:")
            logger.info(f"  Total records: {summary['total_records']}")
            logger.info(f"  Symbols: {summary['symbols']}")
            logger.info(f"  Date range: {summary['date_range']['start']} to {summary['date_range']['end']}")
            
            logger.info("Data download completed successfully!")
            return 0
        else:
            logger.error("Data download failed - no data retrieved")
            return 1
            
    except Exception as e:
        logger.error(f"Error during data download: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
