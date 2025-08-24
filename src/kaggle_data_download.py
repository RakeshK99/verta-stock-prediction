"""
Kaggle dataset downloader for the Huge Stock Market Dataset.
"""

import pandas as pd
import numpy as np
import os
import glob
from typing import List, Dict, Optional
from loguru import logger
from pathlib import Path

from .config import config
from .utils_io import save_csv, save_parquet, ensure_directory


class KaggleDataDownloader:
    """Download and process the Kaggle stock market dataset."""
    
    def __init__(self):
        """Initialize Kaggle data downloader."""
        self.config = config.data
        self.raw_dir = Path(self.config.raw_dir)
        self.stocks_dir = self.raw_dir / "Stocks"
        
    def get_available_symbols(self) -> List[str]:
        """
        Get list of available stock symbols from the dataset.
        
        Returns:
            List of stock symbols
        """
        if not self.stocks_dir.exists():
            logger.error(f"Stocks directory not found: {self.stocks_dir}")
            return []
        
        # Get all .txt files and extract symbols
        stock_files = glob.glob(str(self.stocks_dir / "*.txt"))
        symbols = []
        
        for file_path in stock_files:
            filename = Path(file_path).stem
            # Remove .us suffix and convert to uppercase
            symbol = filename.replace('.us', '').upper()
            symbols.append(symbol)
        
        logger.info(f"Found {len(symbols)} stock symbols in dataset")
        return sorted(symbols)
    
    def load_stock_data(self, symbol: str) -> pd.DataFrame:
        """
        Load data for a specific stock symbol.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            DataFrame with stock data
        """
        # Convert symbol to filename format
        filename = f"{symbol.lower()}.us.txt"
        file_path = self.stocks_dir / filename
        
        if not file_path.exists():
            logger.warning(f"Data file not found for {symbol}: {file_path}")
            return pd.DataFrame()
        
        try:
            # Load CSV data
            df = pd.read_csv(file_path)
            
            # Add symbol column
            df['symbol'] = symbol
            
            # Convert date column
            df['date'] = pd.to_datetime(df['Date'])
            
            # Rename columns to match our standard format
            df = df.rename(columns={
                'Open': 'open',
                'High': 'high', 
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume',
                'OpenInt': 'openint'
            })
            
            # Select and reorder columns
            df = df[['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'openint']]
            
            logger.info(f"Loaded {len(df)} records for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data for {symbol}: {e}")
            return pd.DataFrame()
    
    def load_multiple_symbols(self, symbols: List[str] = None) -> pd.DataFrame:
        """
        Load data for multiple symbols.
        
        Args:
            symbols: List of stock symbols (if None, use config symbols)
            
        Returns:
            Combined DataFrame with all symbols
        """
        if symbols is None:
            symbols = self.config.symbols
        
        # Filter symbols to only include those available in dataset
        available_symbols = self.get_available_symbols()
        valid_symbols = [s for s in symbols if s.upper() in available_symbols]
        
        if not valid_symbols:
            logger.error("No valid symbols found in dataset")
            return pd.DataFrame()
        
        logger.info(f"Loading data for {len(valid_symbols)} symbols: {valid_symbols}")
        
        dataframes = []
        for symbol in valid_symbols:
            df = self.load_stock_data(symbol)
            if not df.empty:
                dataframes.append(df)
        
        if not dataframes:
            logger.error("No data loaded for any symbols")
            return pd.DataFrame()
        
        # Combine all DataFrames
        combined_df = pd.concat(dataframes, ignore_index=True)
        combined_df = combined_df.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        logger.info(f"Combined dataset shape: {combined_df.shape}")
        return combined_df
    
    def filter_by_date_range(self, df: pd.DataFrame, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Filter dataset by date range.
        
        Args:
            df: Input DataFrame
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            Filtered DataFrame
        """
        if start_date:
            df = df[df['date'] >= start_date]
        
        if end_date:
            df = df[df['date'] <= end_date]
        
        logger.info(f"Filtered dataset shape: {df.shape}")
        return df
    
    def create_dataset_summary(self, df: pd.DataFrame) -> Dict:
        """
        Create summary statistics for the dataset.
        
        Args:
            df: Input DataFrame
            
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
    
    def download_and_process(self, symbols: List[str] = None, 
                           start_date: str = None, 
                           end_date: str = None) -> pd.DataFrame:
        """
        Complete download and processing pipeline.
        
        Args:
            symbols: List of stock symbols
            start_date: Start date for filtering
            end_date: End date for filtering
            
        Returns:
            Processed DataFrame
        """
        logger.info("Starting Kaggle dataset processing")
        
        # Load data for specified symbols
        df = self.load_multiple_symbols(symbols)
        
        if df.empty:
            logger.error("No data loaded")
            return df
        
        # Filter by date range
        df = self.filter_by_date_range(df, start_date, end_date)
        
        # Create and save summary
        summary = self.create_dataset_summary(df)
        from .utils_io import save_json
        summary_file = self.raw_dir / "kaggle_dataset_summary.json"
        save_json(summary, str(summary_file))
        
        # Save combined dataset
        combined_file = self.raw_dir / "combined_stock_data.csv"
        save_csv(df, str(combined_file), index=False)
        
        logger.info("Kaggle dataset processing completed successfully!")
        return df


def main():
    """Main function for Kaggle data download."""
    downloader = KaggleDataDownloader()
    
    # Get available symbols
    available_symbols = downloader.get_available_symbols()
    print(f"Available symbols: {len(available_symbols)}")
    print(f"Sample symbols: {available_symbols[:10]}")
    
    # Process dataset
    df = downloader.download_and_process()
    
    if not df.empty:
        print(f"Dataset shape: {df.shape}")
        print(f"Symbols: {df['symbol'].nunique()}")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    else:
        print("Failed to process dataset")


if __name__ == "__main__":
    main()
