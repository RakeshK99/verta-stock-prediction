"""
Data cleaning module for processing raw stock data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from loguru import logger
import os

from .config import config
from .utils_io import load_csv, save_csv, save_parquet, validate_dataframe


class DataCleaner:
    """Clean and preprocess raw stock data."""
    
    def __init__(self):
        """Initialize data cleaner."""
        self.config = config.data
        self.required_columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'symbol']
    
    def load_raw_data(self, filepath: str = None) -> pd.DataFrame:
        """
        Load raw data from file.
        
        Args:
            filepath: Path to raw data file
            
        Returns:
            DataFrame with raw data
        """
        if filepath is None:
            filepath = os.path.join(self.config.raw_dir, "combined_stock_data.csv")
        
        if not os.path.exists(filepath):
            logger.error(f"Raw data file not found: {filepath}")
            return pd.DataFrame()
        
        df = load_csv(filepath)
        logger.info(f"Loaded raw data: {df.shape}")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw stock data.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        if df.empty:
            logger.error("Empty DataFrame provided")
            return df
        
        logger.info("Starting data cleaning process")
        original_shape = df.shape
        
        # Make a copy to avoid modifying original
        df_clean = df.copy()
        
        # 1. Convert date column to datetime
        df_clean = self._convert_date_column(df_clean)
        
        # 2. Handle missing values
        df_clean = self._handle_missing_values(df_clean)
        
        # 3. Remove duplicates
        df_clean = self._remove_duplicates(df_clean)
        
        # 4. Fix data types
        df_clean = self._fix_data_types(df_clean)
        
        # 5. Handle outliers
        df_clean = self._handle_outliers(df_clean)
        
        # 6. Validate data integrity
        df_clean = self._validate_data_integrity(df_clean)
        
        # 7. Sort data
        df_clean = df_clean.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        logger.info(f"Data cleaning completed. Shape: {original_shape} -> {df_clean.shape}")
        return df_clean
    
    def _convert_date_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert date column to datetime format."""
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            logger.info("Converted date column to datetime")
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        # Count missing values before cleaning
        missing_before = df.isnull().sum().sum()
        
        # Forward fill missing values within each symbol
        df = df.groupby('symbol').ffill()
        
        # Backward fill any remaining missing values
        df = df.groupby('symbol').bfill()
        
        # Drop rows with still missing values (should be minimal)
        df = df.dropna()
        
        missing_after = df.isnull().sum().sum()
        logger.info(f"Handled missing values: {missing_before} -> {missing_after}")
        
        return df
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate records."""
        duplicates_before = df.duplicated().sum()
        df = df.drop_duplicates()
        duplicates_after = df.duplicated().sum()
        
        logger.info(f"Removed duplicates: {duplicates_before} -> {duplicates_after}")
        return df
    
    def _fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix data types for numeric columns."""
        # Ensure price columns are numeric
        price_columns = ['open', 'high', 'low', 'close']
        for col in price_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Ensure volume is numeric
        if 'volume' in df.columns:
            df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        
        logger.info("Fixed data types for numeric columns")
        return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle outliers in price and volume data."""
        outliers_removed = 0
        
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            
            # Handle price outliers (extreme price changes)
            symbol_data['returns'] = symbol_data['close'].pct_change()
            
            # Flag extreme returns (>100% or <-100%)
            extreme_returns = symbol_data['returns'].abs() > 1.0
            outliers_removed += extreme_returns.sum()
            
            # Remove rows with extreme returns
            symbol_data = symbol_data[~extreme_returns]
            
            # Handle volume outliers (zero or extremely high volume)
            if 'volume' in symbol_data.columns:
                # Remove zero volume days
                zero_volume = symbol_data['volume'] == 0
                outliers_removed += zero_volume.sum()
                symbol_data = symbol_data[~zero_volume]
                
                # Handle extremely high volume (more than 10x average)
                volume_mean = symbol_data['volume'].mean()
                if volume_mean > 0:
                    high_volume = symbol_data['volume'] > (volume_mean * 10)
                    outliers_removed += high_volume.sum()
                    symbol_data = symbol_data[~high_volume]
            
            # Update DataFrame
            df = df[df['symbol'] != symbol]
            df = pd.concat([df, symbol_data], ignore_index=True)
        
        logger.info(f"Removed {outliers_removed} outlier records")
        return df
    
    def _validate_data_integrity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate data integrity and remove invalid records."""
        invalid_records = 0
        
        # Remove records with negative prices
        negative_prices = (df[['open', 'high', 'low', 'close']] < 0).any(axis=1)
        invalid_records += negative_prices.sum()
        df = df[~negative_prices]
        
        # Remove records where high < low
        invalid_high_low = df['high'] < df['low']
        invalid_records += invalid_high_low.sum()
        df = df[~invalid_high_low]
        
        # Remove records where open/close outside high/low range
        invalid_range = (
            (df['open'] > df['high']) | 
            (df['open'] < df['low']) |
            (df['close'] > df['high']) | 
            (df['close'] < df['low'])
        )
        invalid_records += invalid_range.sum()
        df = df[~invalid_range]
        
        logger.info(f"Removed {invalid_records} invalid records")
        return df
    
    def add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add basic features to cleaned data.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            DataFrame with basic features added
        """
        logger.info("Adding basic features")
        
        df_features = df.copy()
        
        # Add basic price features
        df_features['returns'] = df_features.groupby('symbol')['close'].pct_change()
        df_features['log_returns'] = np.log(df_features['close'] / df_features['close'].shift(1))
        
        # Add volatility (rolling standard deviation of returns)
        df_features['volatility'] = df_features.groupby('symbol')['returns'].rolling(
            window=20, min_periods=1
        ).std().reset_index(0, drop=True)
        
        # Add price ratios
        df_features['high_low_ratio'] = df_features['high'] / df_features['low']
        df_features['close_open_ratio'] = df_features['close'] / df_features['open']
        
        # Add volume features
        if 'volume' in df_features.columns:
            df_features['volume_sma'] = df_features.groupby('symbol')['volume'].rolling(
                window=20, min_periods=1
            ).mean().reset_index(0, drop=True)
            df_features['volume_sma_ratio'] = df_features['volume'] / df_features['volume_sma']
        
        # Add day of week and month features
        df_features['day_of_week'] = df_features['date'].dt.dayofweek
        df_features['month'] = df_features['date'].dt.month
        df_features['quarter'] = df_features['date'].dt.quarter
        
        logger.info("Basic features added successfully")
        return df_features
    
    def create_symbol_summary(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Create summary statistics for each symbol.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            Dictionary with symbol summaries
        """
        summary = {}
        
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol]
            
            summary[symbol] = {
                'records': len(symbol_data),
                'date_range': {
                    'start': symbol_data['date'].min().strftime('%Y-%m-%d'),
                    'end': symbol_data['date'].max().strftime('%Y-%m-%d'),
                    'days': (symbol_data['date'].max() - symbol_data['date'].min()).days
                },
                'price_stats': {
                    'min': symbol_data['close'].min(),
                    'max': symbol_data['close'].max(),
                    'mean': symbol_data['close'].mean(),
                    'std': symbol_data['close'].std()
                },
                'return_stats': {
                    'mean': symbol_data['returns'].mean(),
                    'std': symbol_data['returns'].std(),
                    'min': symbol_data['returns'].min(),
                    'max': symbol_data['returns'].max()
                },
                'volume_stats': {
                    'mean': symbol_data['volume'].mean(),
                    'max': symbol_data['volume'].max(),
                    'min': symbol_data['volume'].min()
                } if 'volume' in symbol_data.columns else {}
            }
        
        return summary
    
    def save_cleaned_data(self, df: pd.DataFrame, format: str = 'parquet') -> None:
        """
        Save cleaned data to file.
        
        Args:
            df: Cleaned DataFrame
            format: Output format ('csv' or 'parquet')
        """
        if format == 'parquet':
            filepath = os.path.join(self.config.interim_dir, "cleaned_stock_data.parquet")
            save_parquet(df, filepath)
        else:
            filepath = os.path.join(self.config.interim_dir, "cleaned_stock_data.csv")
            save_csv(df, filepath, index=False)
        
        logger.info(f"Saved cleaned data to {filepath}")
    
    def process_data(self, input_file: str = None) -> pd.DataFrame:
        """
        Complete data processing pipeline.
        
        Args:
            input_file: Path to input file (optional)
            
        Returns:
            Processed DataFrame
        """
        # Load raw data
        df = self.load_raw_data(input_file)
        
        if df.empty:
            logger.error("No data to process")
            return df
        
        # Clean data
        df_clean = self.clean_data(df)
        
        # Add basic features
        df_features = self.add_basic_features(df_clean)
        
        # Validate final dataset
        if not validate_dataframe(df_features, self.required_columns):
            logger.error("Data validation failed")
            return pd.DataFrame()
        
        # Save cleaned data
        self.save_cleaned_data(df_features)
        
        # Create and save summary
        summary = self.create_symbol_summary(df_features)
        from .utils_io import save_json
        summary_filepath = os.path.join(self.config.interim_dir, "cleaned_data_summary.json")
        save_json(summary, summary_filepath)
        
        logger.info("Data processing completed successfully!")
        return df_features


def main():
    """Main function for data cleaning."""
    cleaner = DataCleaner()
    df = cleaner.process_data()
    
    if not df.empty:
        logger.info(f"Final dataset shape: {df.shape}")
        logger.info(f"Symbols: {df['symbol'].nunique()}")
        logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
    else:
        logger.error("Data processing failed!")


if __name__ == "__main__":
    main()
