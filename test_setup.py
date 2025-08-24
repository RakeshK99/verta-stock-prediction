#!/usr/bin/env python3
"""
Test script to verify Verta project setup and basic functionality.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from src.config import config
        print("✓ Config module imported successfully")
        
        from src.utils_io import save_json, load_json
        print("✓ Utils I/O module imported successfully")
        
        from src.data_download import DataDownloader
        print("✓ Data download module imported successfully")
        
        from src.data_clean import DataCleaner
        print("✓ Data clean module imported successfully")
        
        from src.feature_engineering import FeatureEngineer
        print("✓ Feature engineering module imported successfully")
        
        from src.modeling import StockPredictor
        print("✓ Modeling module imported successfully")
        
        from src.backtest import Backtester
        print("✓ Backtest module imported successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Import error: {e}")
        return False

def test_config():
    """Test configuration loading."""
    print("\nTesting configuration...")
    
    try:
        from src.config import config
        
        # Test basic config structure
        assert hasattr(config, 'data')
        assert hasattr(config, 'features')
        assert hasattr(config, 'models')
        assert hasattr(config, 'backtest')
        assert hasattr(config, 'api')
        
        print("✓ Configuration loaded successfully")
        print(f"  - Symbols: {config.data.symbols}")
        print(f"  - Date range: {config.data.start_date} to {config.data.end_date}")
        print(f"  - Technical indicators: {len(config.features.technical_indicators)}")
        print(f"  - Rolling windows: {config.features.rolling_windows}")
        
        return True
        
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False

def test_directory_structure():
    """Test that required directories exist."""
    print("\nTesting directory structure...")
    
    required_dirs = [
        'data/raw',
        'data/interim', 
        'data/features',
        'models',
        'logs',
        'notebooks',
        'scripts',
        'src'
    ]
    
    all_exist = True
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✓ {directory}/")
        else:
            print(f"✗ {directory}/ (missing)")
            all_exist = False
    
    return all_exist

def test_files():
    """Test that required files exist."""
    print("\nTesting required files...")
    
    required_files = [
        'README.md',
        'requirements.txt',
        'config.yaml',
        'src/__init__.py',
        'src/config.py',
        'src/utils_io.py',
        'src/data_download.py',
        'src/data_clean.py',
        'src/feature_engineering.py',
        'src/modeling.py',
        'src/backtest.py',
        'src/service.py',
        'scripts/download_data.py',
        'scripts/make_features.py',
        'scripts/train.py',
        'scripts/evaluate.py',
        'scripts/backtest.py',
        'notebooks/01_eda.ipynb',
        'notebooks/02_model_dev.ipynb'
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} (missing)")
            all_exist = False
    
    return all_exist

def test_basic_functionality():
    """Test basic functionality."""
    print("\nTesting basic functionality...")
    
    try:
        from src.config import config
        from src.utils_io import save_json, load_json
        
        # Test JSON I/O
        test_data = {'test': 'data', 'number': 42}
        test_file = 'test_output.json'
        
        save_json(test_data, test_file)
        loaded_data = load_json(test_file)
        
        assert test_data == loaded_data
        print("✓ JSON I/O functionality works")
        
        # Clean up test file
        os.remove(test_file)
        
        # Test config methods
        model_path = config.get_model_path('classifier')
        assert model_path == 'models/classifier.pkl'
        print("✓ Config methods work")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality error: {e}")
        return False

def main():
    """Run all tests."""
    print("Verta Project Setup Test")
    print("=" * 50)
    
    tests = [
        ("Directory Structure", test_directory_structure),
        ("Required Files", test_files),
        ("Configuration", test_config),
        ("Module Imports", test_imports),
        ("Basic Functionality", test_basic_functionality)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name:20s} | {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed! Verta project is ready to use.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Download data: python scripts/download_data.py")
        print("3. Clean data: python scripts/make_features.py")
        print("4. Train models: python scripts/train.py")
        print("5. Run backtest: python scripts/backtest.py")
        print("6. Start API: python -m src.service")
    else:
        print(f"\n❌ {total - passed} test(s) failed. Please check the issues above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
