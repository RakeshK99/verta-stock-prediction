"""
Data download module for fetching stock data from various sources.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
from loguru import logger
import time
import os

from .config import config
from .utils_io import save_csv, ensure_directory


class DataDownloader:
    """Download stock data from various sources."""
    
    def __init__(self):
        """Initialize data downloader."""
        self.config = config.data
        ensure_directory(self.config.raw_dir)
    
    def download_stock_data(self, symbol: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Download stock data for a given symbol.
        
        Args:
            symbol: Stock symbol
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Use config dates if not provided
            start_date = start_date or self.config.start_date
            end_date = end_date or self.config.end_date
            
            logger.info(f"Downloading data for {symbol} from {start_date} to {end_date}")
            
            # Download data using yfinance
            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                logger.warning(f"No data found for {symbol}")
                return pd.DataFrame()
            
            # Reset index to make date a column
            df = df.reset_index()
            
            # Rename columns to standard format
            df.columns = [col.lower() for col in df.columns]
            
            # Add symbol column
            df['symbol'] = symbol
            
            # Ensure required columns exist
            required_columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'symbol']
            for col in required_columns:
                if col not in df.columns:
                    logger.error(f"Missing required column: {col}")
                    return pd.DataFrame()
            
            logger.info(f"Downloaded {len(df)} records for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error downloading data for {symbol}: {e}")
            return pd.DataFrame()
    
    def download_multiple_symbols(self, symbols: List[str] = None, 
                                start_date: str = None, 
                                end_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Download data for multiple symbols.
        
        Args:
            symbols: List of stock symbols
            start_date: Start date
            end_date: End date
            
        Returns:
            Dictionary mapping symbols to DataFrames
        """
        symbols = symbols or self.config.symbols
        start_date = start_date or self.config.start_date
        end_date = end_date or self.config.end_date
        
        logger.info(f"Downloading data for {len(symbols)} symbols")
        
        data_dict = {}
        failed_symbols = []
        
        for i, symbol in enumerate(symbols):
            logger.info(f"Processing {i+1}/{len(symbols)}: {symbol}")
            
            df = self.download_stock_data(symbol, start_date, end_date)
            
            if not df.empty:
                data_dict[symbol] = df
                # Save individual symbol data
                self.save_symbol_data(symbol, df)
            else:
                failed_symbols.append(symbol)
            
            # Add delay to avoid rate limiting
            time.sleep(0.5)
        
        if failed_symbols:
            logger.warning(f"Failed to download data for: {failed_symbols}")
        
        logger.info(f"Successfully downloaded data for {len(data_dict)} symbols")
        return data_dict
    
    def save_symbol_data(self, symbol: str, df: pd.DataFrame) -> None:
        """Save individual symbol data to file."""
        filename = f"{symbol}_data.csv"
        filepath = os.path.join(self.config.raw_dir, filename)
        save_csv(df, filepath, index=False)
    
    def download_and_combine(self, symbols: List[str] = None,
                           start_date: str = None,
                           end_date: str = None) -> pd.DataFrame:
        """
        Download data for multiple symbols and combine into single DataFrame.
        
        Args:
            symbols: List of stock symbols
            start_date: Start date
            end_date: End date
            
        Returns:
            Combined DataFrame with all symbols
        """
        data_dict = self.download_multiple_symbols(symbols, start_date, end_date)
        
        if not data_dict:
            logger.error("No data downloaded")
            return pd.DataFrame()
        
        # Combine all DataFrames
        combined_df = pd.concat(data_dict.values(), ignore_index=True)
        
        # Sort by symbol and date
        combined_df = combined_df.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        logger.info(f"Combined data shape: {combined_df.shape}")
        
        # Save combined data
        combined_filepath = os.path.join(self.config.raw_dir, "combined_stock_data.csv")
        save_csv(combined_df, combined_filepath, index=False)
        
        return combined_df
    
    def get_market_data(self, symbols: List[str] = None) -> pd.DataFrame:
        """
        Get market data (SPY, QQQ, etc.) for market context.
        
        Args:
            symbols: List of market symbols (default: ['SPY', 'QQQ', 'IWM'])
            
        Returns:
            DataFrame with market data
        """
        market_symbols = symbols or ['SPY', 'QQQ', 'IWM', 'VTI']
        return self.download_and_combine(market_symbols)
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate downloaded data quality.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'total_records': len(df),
            'symbols': df['symbol'].nunique(),
            'date_range': {
                'start': df['date'].min(),
                'end': df['date'].max()
            },
            'missing_values': df.isnull().sum().to_dict(),
            'duplicates': df.duplicated().sum(),
            'negative_prices': (df[['open', 'high', 'low', 'close']] < 0).any().any(),
            'zero_volumes': (df['volume'] == 0).sum(),
            'price_anomalies': 0,
            'volume_anomalies': 0
        }
        
        # Check for price anomalies (e.g., extreme price changes)
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            # Calculate daily returns
            symbol_data['returns'] = symbol_data['close'].pct_change()
            
            # Flag extreme returns (>50% or <-50%)
            extreme_returns = (symbol_data['returns'].abs() > 0.5).sum()
            validation_results['price_anomalies'] += extreme_returns
            
            # Flag zero volume days
            zero_volume = (symbol_data['volume'] == 0).sum()
            validation_results['volume_anomalies'] += zero_volume
        
        return validation_results
    
    def create_data_summary(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Create summary statistics for downloaded data.
        
        Args:
            df: DataFrame with stock data
            
        Returns:
            Dictionary with summary statistics
        """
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
                },
                'volume_stats': {
                    'mean': symbol_data['volume'].mean(),
                    'max': symbol_data['volume'].max(),
                    'min': symbol_data['volume'].min()
                }
            }
        
        return summary


def main():
    """Main function for data download."""
    downloader = DataDownloader()
    
    # Download data for configured symbols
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
        
        # Save summary
        from .utils_io import save_json
        summary_filepath = os.path.join(config.data.raw_dir, "data_summary.json")
        save_json(summary, summary_filepath)
        
        logger.info("Data download completed successfully!")
    else:
        logger.error("Data download failed!")


if __name__ == "__main__":
    main()
