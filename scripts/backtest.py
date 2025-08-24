#!/usr/bin/env python3
"""
Script to run backtesting for the Verta project.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.backtest import Backtester
from src.config import config
from loguru import logger


def main():
    """Main function for backtesting."""
    logger.info("Starting backtesting process")
    
    try:
        # Initialize backtester
        backtester = Backtester()
        
        # Run complete backtest
        logger.info("Running backtesting pipeline")
        results = backtester.run_complete_backtest()
        
        if results:
            logger.info("Backtesting completed successfully!")
            logger.info("=" * 50)
            
            # Performance metrics
            if 'performance_metrics' in results:
                logger.info("PERFORMANCE METRICS:")
                logger.info("-" * 30)
                metrics = results['performance_metrics']
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        logger.info(f"  {metric}: {value:.4f}")
                    else:
                        logger.info(f"  {metric}: {value}")
            
            # Strategy comparison
            if 'strategy_comparison' in results:
                logger.info("\nSTRATEGY COMPARISON:")
                logger.info("-" * 30)
                for strategy, metrics in results['strategy_comparison'].items():
                    logger.info(f"\n  {strategy.upper()} STRATEGY:")
                    for metric, value in metrics.items():
                        if isinstance(value, float):
                            logger.info(f"    {metric}: {value:.4f}")
                        else:
                            logger.info(f"    {metric}: {value}")
            
            # Trading statistics
            if 'trades' in results:
                total_trades = len(results['trades'])
                logger.info(f"\nTRADING STATISTICS:")
                logger.info("-" * 30)
                logger.info(f"  Total trades: {total_trades}")
                
                if total_trades > 0:
                    # Calculate trade statistics
                    buy_trades = [t for t in results['trades'] if t['action'] == 'buy']
                    sell_trades = [t for t in results['trades'] if t['action'] == 'sell']
                    
                    logger.info(f"  Buy trades: {len(buy_trades)}")
                    logger.info(f"  Sell trades: {len(sell_trades)}")
                    
                    # Calculate average trade cost
                    total_cost = sum(t['cost'] for t in results['trades'])
                    avg_cost = total_cost / total_trades if total_trades > 0 else 0
                    logger.info(f"  Average trade cost: ${avg_cost:.2f}")
            
            logger.info("\nBacktesting completed successfully!")
            return 0
        else:
            logger.error("Backtesting failed - no results generated")
            return 1
            
    except Exception as e:
        logger.error(f"Error during backtesting: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
