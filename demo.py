#!/usr/bin/env python3
"""
Demo script for the Verta stock prediction project.
This script demonstrates the key features and capabilities.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def demo_configuration():
    """Demonstrate configuration system."""
    print("🔧 Configuration Demo")
    print("=" * 50)
    
    try:
        from src.config import config
        
        print(f"Stock symbols: {config.data.symbols}")
        print(f"Date range: {config.data.start_date} to {config.data.end_date}")
        print(f"Technical indicators: {len(config.features.technical_indicators)}")
        print(f"Model types: {config.models.classifier['type']}, {config.models.regressor['type']}")
        print(f"Backtest capital: ${config.backtest.initial_capital:,}")
        
        return True
    except Exception as e:
        print(f"Configuration demo failed: {e}")
        return False

def demo_data_download():
    """Demonstrate data download functionality."""
    print("\n📊 Data Download Demo")
    print("=" * 50)
    
    try:
        from src.data_download import DataDownloader
        
        downloader = DataDownloader()
        
        # Download data for a single symbol
        print("Downloading data for AAPL...")
        df = downloader.download_stock_data("AAPL", "2023-01-01", "2023-12-31")
        
        if not df.empty:
            print(f"✓ Downloaded {len(df)} records for AAPL")
            print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
            print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
            return True
        else:
            print("✗ Data download failed")
            return False
            
    except Exception as e:
        print(f"Data download demo failed: {e}")
        return False

def demo_feature_engineering():
    """Demonstrate feature engineering."""
    print("\n⚙️ Feature Engineering Demo")
    print("=" * 50)
    
    try:
        from src.feature_engineering import FeatureEngineer
        import pandas as pd
        
        # Create sample data
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        sample_data = pd.DataFrame({
            'date': dates,
            'symbol': ['AAPL'] * 100,
            'open': [150 + i * 0.1 for i in range(100)],
            'high': [155 + i * 0.1 for i in range(100)],
            'low': [145 + i * 0.1 for i in range(100)],
            'close': [152 + i * 0.1 for i in range(100)],
            'volume': [1000000 + i * 1000 for i in range(100)]
        })
        
        engineer = FeatureEngineer()
        
        # Add technical indicators
        df_with_indicators = engineer.add_technical_indicators(sample_data)
        print(f"✓ Added technical indicators: {len([col for col in df_with_indicators.columns if any(x in col for x in ['sma', 'rsi', 'macd'])])} features")
        
        # Add rolling statistics
        df_with_stats = engineer.add_rolling_statistics(df_with_indicators)
        print(f"✓ Added rolling statistics: {len([col for col in df_with_stats.columns if 'rolling' in col])} features")
        
        return True
        
    except Exception as e:
        print(f"Feature engineering demo failed: {e}")
        return False

def demo_modeling():
    """Demonstrate modeling capabilities."""
    print("\n🤖 Modeling Demo")
    print("=" * 50)
    
    try:
        from src.modeling import StockPredictor
        import pandas as pd
        import numpy as np
        
        # Create sample feature matrix
        np.random.seed(42)
        n_samples = 1000
        n_features = 20
        
        X = pd.DataFrame(np.random.randn(n_samples, n_features), 
                        columns=[f'feature_{i}' for i in range(n_features)])
        y_class = np.random.randint(0, 2, n_samples)
        y_reg = np.random.randn(n_samples) * 0.02
        
        predictor = StockPredictor()
        
        # Train models
        print("Training classification model...")
        classifier_results = predictor.train_classifier(X, y_class)
        print(f"✓ Classification accuracy: {classifier_results['metrics']['accuracy']:.3f}")
        
        print("Training regression model...")
        regressor_results = predictor.train_regressor(X, y_reg)
        print(f"✓ Regression R²: {regressor_results['metrics']['r2']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"Modeling demo failed: {e}")
        return False

def demo_backtesting():
    """Demonstrate backtesting capabilities."""
    print("\n📈 Backtesting Demo")
    print("=" * 50)
    
    try:
        from src.backtest import Backtester
        import pandas as pd
        import numpy as np
        
        # Create sample backtest data
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=252, freq='D')
        
        # Simulate price data
        returns = np.random.randn(252) * 0.02
        prices = 100 * np.exp(np.cumsum(returns))
        
        sample_data = pd.DataFrame({
            'date': dates,
            'symbol': ['AAPL'] * 252,
            'open': prices * 0.99,
            'high': prices * 1.02,
            'low': prices * 0.98,
            'close': prices,
            'volume': np.random.randint(1000000, 5000000, 252),
            'target_direction': (returns > 0).astype(int),
            'target_return': returns,
            'pred_direction': np.random.randint(0, 2, 252),
            'pred_direction_proba': np.random.rand(252),
            'pred_return': returns + np.random.randn(252) * 0.01
        })
        
        backtester = Backtester()
        
        # Run backtest
        results = backtester.run_backtest(sample_data)
        
        if results:
            metrics = results['performance_metrics']
            print(f"✓ Total return: {metrics['total_return']:.2%}")
            print(f"✓ Sharpe ratio: {metrics['sharpe_ratio']:.3f}")
            print(f"✓ Max drawdown: {metrics['max_drawdown']:.2%}")
            print(f"✓ Total trades: {metrics['total_trades']}")
        
        return True
        
    except Exception as e:
        print(f"Backtesting demo failed: {e}")
        return False

def demo_api():
    """Demonstrate API capabilities."""
    print("\n🌐 API Demo")
    print("=" * 50)
    
    try:
        from src.service import app
        from fastapi.testclient import TestClient
        
        client = TestClient(app)
        
        # Test health endpoint
        response = client.get("/health")
        if response.status_code == 200:
            print("✓ Health endpoint working")
        
        # Test root endpoint
        response = client.get("/")
        if response.status_code == 200:
            print("✓ Root endpoint working")
        
        print("✓ API service ready")
        print("  - Health check: GET /health")
        print("  - Model info: GET /model-info")
        print("  - Predictions: POST /predict")
        print("  - Batch predictions: POST /predict-batch")
        print("  - Available symbols: GET /symbols")
        
        return True
        
    except Exception as e:
        print(f"API demo failed: {e}")
        return False

def main():
    """Run all demos."""
    print("🚀 Verta Stock Prediction Project Demo")
    print("=" * 60)
    
    demos = [
        ("Configuration", demo_configuration),
        ("Data Download", demo_data_download),
        ("Feature Engineering", demo_feature_engineering),
        ("Modeling", demo_modeling),
        ("Backtesting", demo_backtesting),
        ("API Service", demo_api)
    ]
    
    results = []
    for demo_name, demo_func in demos:
        try:
            result = demo_func()
            results.append((demo_name, result))
        except Exception as e:
            print(f"✗ {demo_name} demo failed with exception: {e}")
            results.append((demo_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("DEMO SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for demo_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{demo_name:20s} | {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All demos passed! Verta is working correctly.")
        print("\nReady to use:")
        print("1. Run the complete pipeline with the scripts")
        print("2. Explore the Jupyter notebooks")
        print("3. Start the API service for predictions")
    else:
        print(f"\n⚠️ {total - passed} demo(s) failed. Some features may not work correctly.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
