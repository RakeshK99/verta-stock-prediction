"""
Backtesting module for evaluating trading strategies and measuring performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
from loguru import logger
import os
import empyrical as ep

from .config import config
from .utils_io import load_parquet, save_json, save_csv
from .modeling import StockPredictor


class Backtester:
    """Backtest trading strategies using trained models."""
    
    def __init__(self):
        """Initialize backtester."""
        self.config = config.backtest
        self.data_config = config.data
        self.metrics_config = config.metrics
        
        # Initialize predictor
        self.predictor = StockPredictor()
        self.predictor.load_models()
        
        # Backtest results
        self.results = {}
        self.portfolio_values = {}
        self.trades = {}
    
    def load_data(self, filepath: str = None) -> pd.DataFrame:
        """
        Load data for backtesting.
        
        Args:
            filepath: Path to data file
            
        Returns:
            DataFrame with features and targets
        """
        if filepath is None:
            filepath = os.path.join(self.data_config.features_dir, "feature_matrix.parquet")
        
        if not os.path.exists(filepath):
            logger.error(f"Data file not found: {filepath}")
            return pd.DataFrame()
        
        df = load_parquet(filepath)
        logger.info(f"Loaded data for backtesting: {df.shape}")
        return df
    
    def prepare_backtest_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare data for backtesting.
        
        Args:
            df: Raw data DataFrame
            
        Returns:
            DataFrame prepared for backtesting
        """
        logger.info("Preparing data for backtesting")
        
        # Remove rows with missing targets
        df = df.dropna(subset=['target_direction', 'target_return'])
        
        # Sort by symbol and date
        df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        # Add prediction columns
        df = self._add_predictions(df)
        
        # Add strategy signals
        df = self._add_strategy_signals(df)
        
        logger.info(f"Prepared backtest data: {df.shape}")
        return df
    
    def _add_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add model predictions to the data."""
        logger.info("Adding model predictions")
        
        # Prepare features for prediction
        exclude_columns = ['date', 'symbol', 'target_direction', 'target_return', 
                          'target_direction_5d', 'target_return_5d']
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # Make predictions for each symbol separately
        predictions_list = []
        
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            
            if len(symbol_data) == 0:
                continue
            
            # Prepare features
            X = symbol_data[feature_columns].copy()
            X = X.replace([np.inf, -np.inf], np.nan)
            X = X.fillna(X.mean())
            
            # Make predictions
            if self.predictor.classifier is not None and self.predictor.regressor is not None:
                preds = self.predictor.predict(X)
                
                symbol_data['pred_direction'] = preds['direction']
                symbol_data['pred_direction_proba'] = preds['direction_proba']
                symbol_data['pred_return'] = preds['return']
            
            predictions_list.append(symbol_data)
        
        # Combine predictions
        df_with_predictions = pd.concat(predictions_list, ignore_index=True)
        
        logger.info("Model predictions added successfully")
        return df_with_predictions
    
    def _add_strategy_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trading strategy signals based on predictions."""
        logger.info("Adding strategy signals")
        
        df_signals = df.copy()
        
        # Strategy parameters
        threshold = self.config.strategy['threshold']
        lookback_period = self.config.strategy['lookback_period']
        
        # Process each symbol separately
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            # Simple momentum strategy based on prediction probability
            if 'pred_direction_proba' in symbol_data.columns:
                # Buy signal: high probability of positive return
                symbol_data['buy_signal'] = (symbol_data['pred_direction_proba'] > threshold).astype(int)
                
                # Sell signal: low probability of positive return
                symbol_data['sell_signal'] = (symbol_data['pred_direction_proba'] < (1 - threshold)).astype(int)
                
                # Position signal: 1 for long, -1 for short, 0 for neutral
                symbol_data['position'] = symbol_data['buy_signal'] - symbol_data['sell_signal']
            
            # Alternative: momentum strategy based on predicted returns
            if 'pred_return' in symbol_data.columns:
                # Rolling mean of predicted returns
                symbol_data['pred_return_ma'] = symbol_data['pred_return'].rolling(
                    window=lookback_period, min_periods=1
                ).mean()
                
                # Momentum signal
                symbol_data['momentum_signal'] = np.where(
                    symbol_data['pred_return'] > symbol_data['pred_return_ma'],
                    1,  # Long position
                    -1  # Short position
                )
            
            # Update the main DataFrame
            df_signals = df_signals[df_signals['symbol'] != symbol]
            df_signals = pd.concat([df_signals, symbol_data], ignore_index=True)
        
        logger.info("Strategy signals added successfully")
        return df_signals
    
    def run_backtest(self, df: pd.DataFrame, strategy_type: str = 'momentum') -> Dict[str, Any]:
        """
        Run backtest for a given strategy.
        
        Args:
            df: DataFrame with signals
            strategy_type: Type of strategy to test
            
        Returns:
            Dictionary with backtest results
        """
        logger.info(f"Running backtest for {strategy_type} strategy")
        
        initial_capital = self.config.initial_capital
        transaction_cost_pct = self.config.transaction_cost_pct
        slippage_pct = self.config.slippage_pct
        position_size_pct = self.config.position_size_pct
        
        # Initialize portfolio tracking
        portfolio_values = []
        trades = []
        current_capital = initial_capital
        current_positions = {}
        
        # Process each symbol separately
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date')
            
            symbol_capital = initial_capital * position_size_pct
            symbol_positions = []
            
            for i, row in symbol_data.iterrows():
                date = row['date']
                close_price = row['close']
                
                # Get position signal
                if strategy_type == 'momentum' and 'momentum_signal' in row:
                    position_signal = row['momentum_signal']
                elif 'position' in row:
                    position_signal = row['position']
                else:
                    position_signal = 0
                
                # Calculate position size
                if position_signal != 0:
                    # Calculate shares to buy/sell
                    shares = int(symbol_capital * abs(position_signal) / close_price)
                    
                    if shares > 0:
                        # Calculate transaction costs
                        transaction_cost = shares * close_price * transaction_cost_pct
                        slippage_cost = shares * close_price * slippage_pct
                        total_cost = transaction_cost + slippage_cost
                        
                        # Update capital
                        if position_signal > 0:  # Buy
                            symbol_capital -= (shares * close_price + total_cost)
                        else:  # Sell
                            symbol_capital += (shares * close_price - total_cost)
                        
                        # Record trade
                        trades.append({
                            'date': date,
                            'symbol': symbol,
                            'action': 'buy' if position_signal > 0 else 'sell',
                            'shares': shares,
                            'price': close_price,
                            'cost': total_cost,
                            'capital': symbol_capital
                        })
                
                # Calculate current portfolio value
                portfolio_value = symbol_capital
                if symbol in current_positions:
                    portfolio_value += current_positions[symbol] * close_price
                
                portfolio_values.append({
                    'date': date,
                    'symbol': symbol,
                    'portfolio_value': portfolio_value,
                    'capital': symbol_capital,
                    'position_signal': position_signal
                })
        
        # Aggregate portfolio values across symbols
        portfolio_df = pd.DataFrame(portfolio_values)
        portfolio_df = portfolio_df.groupby('date')['portfolio_value'].sum().reset_index()
        portfolio_df['cumulative_return'] = portfolio_df['portfolio_value'] / initial_capital - 1
        
        # Calculate performance metrics
        returns = portfolio_df['portfolio_value'].pct_change().dropna()
        
        performance_metrics = {
            'total_return': portfolio_df['cumulative_return'].iloc[-1],
            'annualized_return': ep.annual_return(returns),
            'volatility': ep.annual_volatility(returns),
            'sharpe_ratio': ep.sharpe_ratio(returns),
            'sortino_ratio': ep.sortino_ratio(returns),
            'max_drawdown': ep.max_drawdown(returns),
            'calmar_ratio': ep.calmar_ratio(returns),
            'win_rate': len(returns[returns > 0]) / len(returns),
            'total_trades': len(trades),
            'final_portfolio_value': portfolio_df['portfolio_value'].iloc[-1]
        }
        
        # Store results
        self.results = {
            'performance_metrics': performance_metrics,
            'portfolio_values': portfolio_df,
            'trades': trades,
            'strategy_type': strategy_type
        }
        
        logger.info("Backtest completed successfully")
        logger.info(f"Total return: {performance_metrics['total_return']:.2%}")
        logger.info(f"Sharpe ratio: {performance_metrics['sharpe_ratio']:.2f}")
        logger.info(f"Max drawdown: {performance_metrics['max_drawdown']:.2%}")
        
        return self.results
    
    def compare_strategies(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compare multiple trading strategies.
        
        Args:
            df: DataFrame with signals
            
        Returns:
            Dictionary with comparison results
        """
        logger.info("Comparing multiple strategies")
        
        strategies = ['momentum', 'probability']
        comparison_results = {}
        
        for strategy in strategies:
            logger.info(f"Testing {strategy} strategy")
            results = self.run_backtest(df, strategy)
            comparison_results[strategy] = results['performance_metrics']
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_results).T
        
        # Store comparison results
        self.results['strategy_comparison'] = comparison_results
        self.results['comparison_dataframe'] = comparison_df
        
        logger.info("Strategy comparison completed")
        return comparison_results
    
    def calculate_risk_metrics(self, returns: pd.Series) -> Dict[str, float]:
        """
        Calculate comprehensive risk metrics.
        
        Args:
            returns: Series of returns
            
        Returns:
            Dictionary with risk metrics
        """
        metrics = {
            'var_95': ep.value_at_risk(returns, cutoff=0.05),
            'cvar_95': ep.conditional_value_at_risk(returns, cutoff=0.05),
            'var_99': ep.value_at_risk(returns, cutoff=0.01),
            'cvar_99': ep.conditional_value_at_risk(returns, cutoff=0.01),
            'downside_deviation': ep.downside_deviation(returns),
            'upside_capture': ep.up_capture(returns, returns),
            'downside_capture': ep.down_capture(returns, returns),
            'beta': ep.beta(returns, returns),
            'alpha': ep.alpha(returns, returns),
            'information_ratio': ep.information_ratio(returns, returns),
            'tail_ratio': ep.tail_ratio(returns)
        }
        
        return metrics
    
    def save_results(self, output_dir: str = None) -> None:
        """
        Save backtest results to files.
        
        Args:
            output_dir: Output directory (optional)
        """
        if output_dir is None:
            output_dir = 'models'
        
        # Save performance metrics
        if 'performance_metrics' in self.results:
            metrics_file = os.path.join(output_dir, 'backtest_metrics.json')
            save_json(self.results['performance_metrics'], metrics_file)
        
        # Save portfolio values
        if 'portfolio_values' in self.results:
            portfolio_file = os.path.join(output_dir, 'portfolio_values.csv')
            save_csv(self.results['portfolio_values'], portfolio_file, index=False)
        
        # Save trades
        if 'trades' in self.results:
            trades_file = os.path.join(output_dir, 'trades.csv')
            trades_df = pd.DataFrame(self.results['trades'])
            save_csv(trades_df, trades_file, index=False)
        
        # Save strategy comparison
        if 'strategy_comparison' in self.results:
            comparison_file = os.path.join(output_dir, 'strategy_comparison.json')
            save_json(self.results['strategy_comparison'], comparison_file)
        
        logger.info(f"Backtest results saved to {output_dir}")
    
    def run_complete_backtest(self, input_file: str = None) -> Dict[str, Any]:
        """
        Run complete backtesting pipeline.
        
        Args:
            input_file: Path to input file (optional)
            
        Returns:
            Dictionary with all backtest results
        """
        # Load data
        df = self.load_data(input_file)
        
        if df.empty:
            logger.error("No data to backtest")
            return {}
        
        # Prepare data
        df_prepared = self.prepare_backtest_data(df)
        
        # Run backtest
        results = self.run_backtest(df_prepared)
        
        # Compare strategies
        comparison = self.compare_strategies(df_prepared)
        
        # Save results
        self.save_results()
        
        logger.info("Complete backtesting pipeline finished!")
        
        return self.results


def main():
    """Main function for backtesting."""
    backtester = Backtester()
    results = backtester.run_complete_backtest()
    
    if results:
        logger.info("Backtesting completed successfully!")
        logger.info("Performance metrics:")
        for metric, value in results['performance_metrics'].items():
            if isinstance(value, float):
                logger.info(f"  {metric}: {value:.4f}")
            else:
                logger.info(f"  {metric}: {value}")
    else:
        logger.error("Backtesting failed!")


if __name__ == "__main__":
    main()
