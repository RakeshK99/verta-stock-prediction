"""
Feature engineering module for creating technical indicators and rolling statistics.
"""

import pandas as pd
import numpy as np
import ta
from typing import Dict, List, Optional, Tuple
from loguru import logger
import os

from .config import config
from .utils_io import load_parquet, save_parquet, validate_dataframe


class FeatureEngineer:
    """Engineer features from cleaned stock data."""
    
    def __init__(self):
        """Initialize feature engineer."""
        self.config = config.features
        self.data_config = config.data
    
    def load_cleaned_data(self, filepath: str = None) -> pd.DataFrame:
        """
        Load cleaned data from file.
        
        Args:
            filepath: Path to cleaned data file
            
        Returns:
            DataFrame with cleaned data
        """
        if filepath is None:
            filepath = os.path.join(self.data_config.interim_dir, "cleaned_stock_data.parquet")
        
        if not os.path.exists(filepath):
            logger.error(f"Cleaned data file not found: {filepath}")
            return pd.DataFrame()
        
        df = load_parquet(filepath)
        logger.info(f"Loaded cleaned data: {df.shape}")
        return df
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to the dataset.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with technical indicators
        """
        logger.info("Adding technical indicators")
        
        df_features = df.copy()
        
        # Process each symbol separately
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            # Add technical indicators using ta library
            symbol_data = self._add_ta_indicators(symbol_data)
            
            # Update the main DataFrame
            df_features = df_features[df_features['symbol'] != symbol]
            df_features = pd.concat([df_features, symbol_data], ignore_index=True)
        
        logger.info("Technical indicators added successfully")
        return df_features
    
    def _add_ta_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators using the ta library."""
        # Trend indicators
        if 'sma' in self.config.technical_indicators:
            df['sma_20'] = ta.trend.sma_indicator(df['close'], window=20)
            df['sma_50'] = ta.trend.sma_indicator(df['close'], window=50)
            df['sma_200'] = ta.trend.sma_indicator(df['close'], window=200)
        
        if 'ema' in self.config.technical_indicators:
            df['ema_12'] = ta.trend.ema_indicator(df['close'], window=12)
            df['ema_26'] = ta.trend.ema_indicator(df['close'], window=26)
        
        if 'macd' in self.config.technical_indicators:
            df['macd'] = ta.trend.macd(df['close'])
            df['macd_signal'] = ta.trend.macd_signal(df['close'])
            df['macd_diff'] = ta.trend.macd_diff(df['close'])
        
        if 'adx' in self.config.technical_indicators:
            df['adx'] = ta.trend.adx(df['high'], df['low'], df['close'])
            df['adx_pos'] = ta.trend.adx_pos(df['high'], df['low'], df['close'])
            df['adx_neg'] = ta.trend.adx_neg(df['high'], df['low'], df['close'])
        
        # Momentum indicators
        if 'rsi' in self.config.technical_indicators:
            df['rsi'] = ta.momentum.rsi(df['close'])
        
        if 'stochastic' in self.config.technical_indicators:
            df['stoch'] = ta.momentum.stoch(df['high'], df['low'], df['close'])
            df['stoch_signal'] = ta.momentum.stoch_signal(df['high'], df['low'], df['close'])
        
        if 'williams_r' in self.config.technical_indicators:
            df['williams_r'] = ta.momentum.williams_r(df['high'], df['low'], df['close'])
        
        if 'cci' in self.config.technical_indicators:
            df['cci'] = ta.trend.cci(df['high'], df['low'], df['close'])
        
        # Volatility indicators
        if 'bollinger_bands' in self.config.technical_indicators:
            bb = ta.volatility.BollingerBands(df['close'])
            df['bb_high'] = bb.bollinger_hband()
            df['bb_low'] = bb.bollinger_lband()
            df['bb_mid'] = bb.bollinger_mavg()
            df['bb_width'] = bb.bollinger_wband()
            df['bb_pct'] = bb.bollinger_pband()
        
        # Volume indicators
        if 'obv' in self.config.technical_indicators:
            df['obv'] = ta.volume.on_balance_volume(df['close'], df['volume'])
        
        if 'money_flow_index' in self.config.volume_features:
            df['mfi'] = ta.volume.money_flow_index(df['high'], df['low'], df['close'], df['volume'])
        
        return df
    
    def add_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling statistics to the dataset.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with rolling statistics
        """
        logger.info("Adding rolling statistics")
        
        df_features = df.copy()
        
        # Process each symbol separately
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            # Add rolling statistics for different windows
            for window in self.config.rolling_windows:
                symbol_data = self._add_rolling_stats(symbol_data, window)
            
            # Update the main DataFrame
            df_features = df_features[df_features['symbol'] != symbol]
            df_features = pd.concat([df_features, symbol_data], ignore_index=True)
        
        logger.info("Rolling statistics added successfully")
        return df_features
    
    def _add_rolling_stats(self, df: pd.DataFrame, window: int) -> pd.DataFrame:
        """Add rolling statistics for a specific window."""
        # Price-based rolling statistics
        price_columns = ['close', 'high', 'low', 'open']
        
        for col in price_columns:
            if col in df.columns:
                # Basic statistics
                if 'mean' in self.config.rolling_stats:
                    df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window=window, min_periods=1).mean()
                
                if 'std' in self.config.rolling_stats:
                    df[f'{col}_rolling_std_{window}'] = df[col].rolling(window=window, min_periods=1).std()
                
                if 'min' in self.config.rolling_stats:
                    df[f'{col}_rolling_min_{window}'] = df[col].rolling(window=window, min_periods=1).min()
                
                if 'max' in self.config.rolling_stats:
                    df[f'{col}_rolling_max_{window}'] = df[col].rolling(window=window, min_periods=1).max()
                
                if 'skew' in self.config.rolling_stats:
                    df[f'{col}_rolling_skew_{window}'] = df[col].rolling(window=window, min_periods=1).skew()
                
                if 'kurt' in self.config.rolling_stats:
                    df[f'{col}_rolling_kurt_{window}'] = df[col].rolling(window=window, min_periods=1).kurt()
        
        # Return-based rolling statistics
        if 'returns' in df.columns:
            if 'mean' in self.config.rolling_stats:
                df[f'returns_rolling_mean_{window}'] = df['returns'].rolling(window=window, min_periods=1).mean()
            
            if 'std' in self.config.rolling_stats:
                df[f'returns_rolling_std_{window}'] = df['returns'].rolling(window=window, min_periods=1).std()
            
            if 'volatility' in self.config.price_features:
                df[f'volatility_{window}'] = df['returns'].rolling(window=window, min_periods=1).std() * np.sqrt(252)
        
        # Volume-based rolling statistics
        if 'volume' in df.columns:
            if 'mean' in self.config.rolling_stats:
                df[f'volume_rolling_mean_{window}'] = df['volume'].rolling(window=window, min_periods=1).mean()
            
            if 'std' in self.config.rolling_stats:
                df[f'volume_rolling_std_{window}'] = df['volume'].rolling(window=window, min_periods=1).std()
        
        return df
    
    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add price-based features.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with price features
        """
        logger.info("Adding price features")
        
        df_features = df.copy()
        
        # Process each symbol separately
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            # Price momentum features
            symbol_data['price_momentum_5'] = symbol_data['close'].pct_change(5)
            symbol_data['price_momentum_10'] = symbol_data['close'].pct_change(10)
            symbol_data['price_momentum_20'] = symbol_data['close'].pct_change(20)
            
            # Price acceleration
            symbol_data['price_acceleration'] = symbol_data['price_momentum_5'].diff()
            
            # Price range features
            symbol_data['daily_range'] = (symbol_data['high'] - symbol_data['low']) / symbol_data['close']
            symbol_data['gap'] = (symbol_data['open'] - symbol_data['close'].shift(1)) / symbol_data['close'].shift(1)
            
            # Support and resistance levels (simplified)
            symbol_data['resistance_20'] = symbol_data['high'].rolling(window=20, min_periods=1).max()
            symbol_data['support_20'] = symbol_data['low'].rolling(window=20, min_periods=1).min()
            
            # Price position relative to range
            symbol_data['price_position'] = (symbol_data['close'] - symbol_data['support_20']) / (symbol_data['resistance_20'] - symbol_data['support_20'])
            
            # Update the main DataFrame
            df_features = df_features[df_features['symbol'] != symbol]
            df_features = pd.concat([df_features, symbol_data], ignore_index=True)
        
        logger.info("Price features added successfully")
        return df_features
    
    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add volume-based features.
        
        Args:
            df: DataFrame with volume data
            
        Returns:
            DataFrame with volume features
        """
        logger.info("Adding volume features")
        
        df_features = df.copy()
        
        # Process each symbol separately
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            if 'volume' in symbol_data.columns:
                # Volume momentum
                symbol_data['volume_momentum_5'] = symbol_data['volume'].pct_change(5)
                symbol_data['volume_momentum_10'] = symbol_data['volume'].pct_change(10)
                
                # Volume-price trend
                symbol_data['volume_price_trend'] = (symbol_data['volume'] * symbol_data['returns']).cumsum()
                
                # Volume ratio features
                symbol_data['volume_ratio_5'] = symbol_data['volume'] / symbol_data['volume'].rolling(window=5, min_periods=1).mean()
                symbol_data['volume_ratio_20'] = symbol_data['volume'] / symbol_data['volume'].rolling(window=20, min_periods=1).mean()
                
                # Volume volatility
                symbol_data['volume_volatility'] = symbol_data['volume'].rolling(window=20, min_periods=1).std() / symbol_data['volume'].rolling(window=20, min_periods=1).mean()
                
                # Update the main DataFrame
                df_features = df_features[df_features['symbol'] != symbol]
                df_features = pd.concat([df_features, symbol_data], ignore_index=True)
        
        logger.info("Volume features added successfully")
        return df_features
    
    def create_target_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create target variables for prediction.
        
        Args:
            df: DataFrame with features
            
        Returns:
            DataFrame with target variables
        """
        logger.info("Creating target variables")
        
        df_targets = df.copy()
        
        # Process each symbol separately
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            # Next day return (regression target)
            symbol_data['target_return'] = symbol_data['close'].shift(-1) / symbol_data['close'] - 1
            
            # Next day direction (classification target)
            symbol_data['target_direction'] = (symbol_data['target_return'] > 0).astype(int)
            
            # Multi-day returns
            symbol_data['target_return_5d'] = symbol_data['close'].shift(-5) / symbol_data['close'] - 1
            symbol_data['target_direction_5d'] = (symbol_data['target_return_5d'] > 0).astype(int)
            
            # Update the main DataFrame
            df_targets = df_targets[df_targets['symbol'] != symbol]
            df_targets = pd.concat([df_targets, symbol_data], ignore_index=True)
        
        logger.info("Target variables created successfully")
        return df_targets
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in feature matrix.
        
        Args:
            df: DataFrame with features
            
        Returns:
            DataFrame with missing values handled
        """
        logger.info("Handling missing values in feature matrix")
        
        # Count missing values before handling
        missing_before = df.isnull().sum().sum()
        
        # Forward fill missing values within each symbol
        df = df.groupby('symbol').ffill()
        
        # Backward fill any remaining missing values
        df = df.groupby('symbol').bfill()
        
        # Drop rows with still missing values
        df = df.dropna()
        
        missing_after = df.isnull().sum().sum()
        logger.info(f"Handled missing values: {missing_before} -> {missing_after}")
        
        return df
    
    def save_feature_matrix(self, df: pd.DataFrame, filename: str = "feature_matrix.parquet") -> None:
        """
        Save feature matrix to file.
        
        Args:
            df: Feature matrix DataFrame
            filename: Output filename
        """
        filepath = os.path.join(self.data_config.features_dir, filename)
        save_parquet(df, filepath)
        logger.info(f"Saved feature matrix to {filepath}")
    
    def create_feature_summary(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Create summary of engineered features.
        
        Args:
            df: Feature matrix DataFrame
            
        Returns:
            Dictionary with feature summary
        """
        summary = {
            'total_features': len(df.columns),
            'feature_categories': {
                'price_features': len([col for col in df.columns if 'close' in col or 'high' in col or 'low' in col or 'open' in col]),
                'volume_features': len([col for col in df.columns if 'volume' in col]),
                'technical_indicators': len([col for col in df.columns if any(indicator in col for indicator in ['sma', 'ema', 'rsi', 'macd', 'bb', 'adx', 'stoch', 'williams', 'cci', 'obv', 'mfi'])]),
                'rolling_statistics': len([col for col in df.columns if 'rolling' in col]),
                'target_variables': len([col for col in df.columns if 'target' in col])
            },
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.value_counts().to_dict()
        }
        
        return summary
    
    def engineer_features(self, input_file: str = None) -> pd.DataFrame:
        """
        Complete feature engineering pipeline.
        
        Args:
            input_file: Path to input file (optional)
            
        Returns:
            Feature matrix DataFrame
        """
        # Load cleaned data
        df = self.load_cleaned_data(input_file)
        
        if df.empty:
            logger.error("No data to engineer features from")
            return df
        
        # Add technical indicators
        df = self.add_technical_indicators(df)
        
        # Add rolling statistics
        df = self.add_rolling_statistics(df)
        
        # Add price features
        df = self.add_price_features(df)
        
        # Add volume features
        df = self.add_volume_features(df)
        
        # Create target variables
        df = self.create_target_variables(df)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Validate final feature matrix
        if not validate_dataframe(df):
            logger.error("Feature matrix validation failed")
            return pd.DataFrame()
        
        # Save feature matrix
        self.save_feature_matrix(df)
        
        # Create and save feature summary
        summary = self.create_feature_summary(df)
        from .utils_io import save_json
        summary_filepath = os.path.join(self.data_config.features_dir, "feature_summary.json")
        save_json(summary, summary_filepath)
        
        logger.info("Feature engineering completed successfully!")
        return df


def main():
    """Main function for feature engineering."""
    engineer = FeatureEngineer()
    df = engineer.engineer_features()
    
    if not df.empty:
        logger.info(f"Feature matrix shape: {df.shape}")
        logger.info(f"Number of features: {len(df.columns)}")
        logger.info(f"Symbols: {df['symbol'].nunique()}")
        logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
    else:
        logger.error("Feature engineering failed!")


if __name__ == "__main__":
    main()
