#!/usr/bin/env python3
"""
Simplified data cleaning script for the Kaggle dataset.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from loguru import logger
from src.config import config
from src.utils_io import save_csv, save_parquet, save_json


def clean_kaggle_data():
    """Clean and process the Kaggle dataset."""
    logger.info("Starting Kaggle data cleaning process")
    
    try:
        # Load raw data
        raw_file = os.path.join(config.data.raw_dir, "combined_stock_data.csv")
        df = pd.read_csv(raw_file)
        logger.info(f"Loaded raw data: {df.shape}")
        
        # Convert date column
        df['date'] = pd.to_datetime(df['date'])
        logger.info("Converted date column")
        
        # Handle missing values
        missing_before = df.isnull().sum().sum()
        logger.info(f"Missing values before cleaning: {missing_before}")
        
        # Forward fill missing values within each symbol
        df = df.groupby('symbol').ffill()
        
        # Backward fill any remaining missing values
        df = df.groupby('symbol').bfill()
        
        # Drop rows with still missing values
        df = df.dropna()
        
        missing_after = df.isnull().sum().sum()
        logger.info(f"Missing values after cleaning: {missing_after}")
        
        # Remove duplicates
        duplicates_before = df.duplicated().sum()
        df = df.drop_duplicates()
        duplicates_after = df.duplicated().sum()
        logger.info(f"Removed duplicates: {duplicates_before} -> {duplicates_after}")
        
        # Fix data types
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'openint']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        logger.info("Fixed data types")
        
        # Handle outliers (remove extreme price changes)
        df['returns'] = df.groupby('symbol')['close'].pct_change()
        extreme_returns = df['returns'].abs() > 1.0  # Remove >100% changes
        outliers_removed = extreme_returns.sum()
        df = df[~extreme_returns]
        logger.info(f"Removed {outliers_removed} outlier records")
        
        # Validate data integrity
        invalid_records = 0
        
        # Remove negative prices
        negative_prices = (df[['open', 'high', 'low', 'close']] < 0).any(axis=1)
        invalid_records += negative_prices.sum()
        df = df[~negative_prices]
        
        # Remove records where high < low
        invalid_high_low = df['high'] < df['low']
        invalid_records += invalid_high_low.sum()
        df = df[~invalid_high_low]
        
        logger.info(f"Removed {invalid_records} invalid records")
        
        # Sort data
        df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        # Add basic features
        logger.info("Adding basic features")
        
        # Returns
        df['returns'] = df.groupby('symbol')['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Volatility
        df['volatility'] = df.groupby('symbol')['returns'].rolling(
            window=20, min_periods=1
        ).std().reset_index(0, drop=True)
        
        # Price ratios
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        
        # Volume features
        df['volume_sma'] = df.groupby('symbol')['volume'].rolling(
            window=20, min_periods=1
        ).mean().reset_index(0, drop=True)
        df['volume_sma_ratio'] = df['volume'] / df['volume_sma']
        
        # Time features
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        
        # Handle missing values in new features
        df = df.dropna()
        
        logger.info(f"Final cleaned data shape: {df.shape}")
        
        # Save cleaned data
        cleaned_file = os.path.join(config.data.interim_dir, "cleaned_stock_data.parquet")
        save_parquet(df, cleaned_file)
        logger.info(f"Saved cleaned data to {cleaned_file}")
        
        # Create summary
        summary = {
            'total_records': len(df),
            'symbols': df['symbol'].nunique(),
            'date_range': {
                'start': df['date'].min().strftime('%Y-%m-%d'),
                'end': df['date'].max().strftime('%Y-%m-%d'),
                'days': (df['date'].max() - df['date'].min()).days
            },
            'symbol_stats': {}
        }
        
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol]
            summary['symbol_stats'][symbol] = {
                'records': len(symbol_data),
                'date_range': {
                    'start': symbol_data['date'].min().strftime('%Y-%m-%d'),
                    'end': symbol_data['date'].max().strftime('%Y-%m-%d')
                },
                'price_range': {
                    'min': symbol_data['close'].min(),
                    'max': symbol_data['close'].max(),
                    'mean': symbol_data['close'].mean()
                }
            }
        
        summary_file = os.path.join(config.data.interim_dir, "cleaned_data_summary.json")
        save_json(summary, summary_file)
        logger.info(f"Saved summary to {summary_file}")
        
        logger.info("Data cleaning completed successfully!")
        return df
        
    except Exception as e:
        logger.error(f"Error during data cleaning: {e}")
        return pd.DataFrame()


def main():
    """Main function."""
    df = clean_kaggle_data()
    
    if not df.empty:
        logger.info("Data cleaning completed successfully!")
        logger.info(f"Final dataset shape: {df.shape}")
        logger.info(f"Symbols: {df['symbol'].nunique()}")
        logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
        return 0
    else:
        logger.error("Data cleaning failed!")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
