#!/usr/bin/env python3
"""
Script to process the Kaggle stock market dataset for the Verta project.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.kaggle_data_download import KaggleDataDownloader
from src.config import config
from loguru import logger


def main():
    """Main function for processing Kaggle dataset."""
    logger.info("Starting Kaggle dataset processing")
    
    try:
        # Initialize Kaggle data downloader
        downloader = KaggleDataDownloader()
        
        # Get available symbols
        available_symbols = downloader.get_available_symbols()
        logger.info(f"Found {len(available_symbols)} symbols in dataset")
        
        # Show sample of available symbols
        sample_symbols = available_symbols[:20]
        logger.info(f"Sample symbols: {sample_symbols}")
        
        # Check if our configured symbols are available
        config_symbols = [s.upper() for s in config.data.symbols]
        valid_symbols = [s for s in config_symbols if s in available_symbols]
        logger.info(f"Valid symbols from config: {valid_symbols}")
        
        # Process dataset with configured symbols and date range
        df = downloader.download_and_process(
            symbols=valid_symbols,
            start_date=config.data.start_date,
            end_date=config.data.end_date
        )
        
        if not df.empty:
            logger.info("Kaggle dataset processing completed successfully!")
            logger.info(f"Final dataset shape: {df.shape}")
            logger.info(f"Symbols processed: {df['symbol'].nunique()}")
            logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
            
            # Show summary statistics
            summary_stats = downloader.create_dataset_summary(df)
            logger.info(f"Total records: {summary_stats['total_records']:,}")
            logger.info(f"Date range: {summary_stats['date_range']['start']} to {summary_stats['date_range']['end']}")
            
            return 0
        else:
            logger.error("Failed to process Kaggle dataset")
            return 1
            
    except Exception as e:
        logger.error(f"Error during Kaggle dataset processing: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
