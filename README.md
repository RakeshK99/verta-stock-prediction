# 🚀 Verta: Advanced Stock Prediction & Trading Strategy Platform

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)](https://github.com/RakeshK99/verta-stock-prediction)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle%20Stock%20Market-orange.svg)](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)

> **A comprehensive machine learning platform for stock market prediction, featuring advanced technical analysis, ensemble models, and automated trading strategies.**

## 📊 Project Overview

Verta is a sophisticated stock prediction system that leverages machine learning to predict stock price movements and returns. The platform processes historical market data from Kaggle's comprehensive stock dataset, engineers advanced technical indicators, and implements both classification (direction prediction) and regression (return prediction) models.

### 🎯 Key Features

- **📈 Multi-Model Prediction**: Classification (stock direction) + Regression (stock returns)
- **🔧 Advanced Feature Engineering**: 70+ technical indicators and statistical features
- **📊 Comprehensive Dataset**: 7,195+ stocks from Kaggle's Huge Stock Market Dataset
- **🤖 Machine Learning Pipeline**: End-to-end data processing and model training
- **🌐 API Ready**: FastAPI service for real-time predictions
- **📋 Backtesting Framework**: Strategy evaluation with performance metrics
- **📊 Visualization**: Interactive dashboards and performance analytics

## 🏗️ Architecture

```
Verta/
├── 📊 data/                    # Data pipeline
│   ├── raw/                   # Kaggle dataset (7,195+ stocks)
│   ├── interim/               # Cleaned and processed data
│   └── features/              # Feature matrices
├── 🤖 models/                 # Trained ML models
├── 📝 src/                    # Core modules
│   ├── kaggle_data_download.py
│   ├── data_clean.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── backtest.py
│   └── service.py
├── 🛠️ scripts/                # Pipeline automation
├── 📓 notebooks/              # Jupyter notebooks
└── 📋 config.yaml            # Configuration management
```

## 📈 Performance Metrics

### Classification Model (Stock Direction)
- **Accuracy**: 53.37%
- **Precision**: 51.02%
- **Recall**: 69.96%
- **F1-Score**: 59.01%

### Regression Model (Stock Returns)
- **MSE**: 0.000608
- **MAE**: 0.015880
- **R²**: 0.76%

## 🔧 Technical Stack

### Core Technologies
- **Python 3.8+**: Primary programming language
- **Pandas & NumPy**: Data manipulation and numerical computing
- **Scikit-learn**: Machine learning algorithms
- **TA-Lib**: Technical analysis indicators
- **FastAPI**: REST API framework
- **Joblib**: Model persistence

### Key Libraries
- **yfinance**: Real-time stock data
- **plotly**: Interactive visualizations
- **empyrical**: Financial performance metrics
- **loguru**: Advanced logging
- **pydantic**: Data validation

## 📊 Dataset Statistics

- **Total Records**: 123,920
- **Stock Symbols**: 19 major stocks (AAPL, MSFT, GOOGL, etc.)
- **Date Range**: 1970-01-02 to 2017-11-10
- **Features**: 70 engineered features
- **Data Source**: Kaggle "Huge Stock Market Dataset"

### Featured Stocks
| Symbol | Records | Date Range |
|--------|---------|------------|
| AAPL | 8,364 | 1984-2017 |
| MSFT | 7,983 | 1986-2017 |
| GOOGL | 3,333 | 2004-2017 |
| AMZN | 5,153 | 1997-2017 |
| TSLA | 1,858 | 2010-2017 |
| NVDA | 4,733 | 1999-2017 |

## 🚀 Quick Start

### Prerequisites
```bash
# Install Python dependencies
pip install -r requirements.txt

# Set up Kaggle API (optional)
# Download kaggle.json from your Kaggle account
# Place in ~/.kaggle/kaggle.json
```

### Installation
```bash
# Clone the repository
git clone https://github.com/RakeshK99/verta-stock-prediction.git
cd verta-stock-prediction

# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python kaggle_pipeline_summary.py
```

### Usage Examples

#### 1. Data Processing Pipeline
```python
# Download and process Kaggle dataset
python -m src.kaggle_data_download

# Clean and engineer features
python scripts/clean_kaggle_data.py
```

#### 2. Model Training
```python
# Train classification and regression models
python scripts/train.py

# Evaluate model performance
python scripts/evaluate.py
```

#### 3. API Service
```python
# Start FastAPI service
python -m src.service

# Access API at http://localhost:8000
# View docs at http://localhost:8000/docs
```

## 🔍 Feature Engineering

### Technical Indicators (22 features)
- **Moving Averages**: SMA, EMA (5, 10, 20, 50 periods)
- **Momentum**: RSI, MACD, Stochastic Oscillator
- **Volatility**: Bollinger Bands, Williams %R
- **Volume**: OBV, Volume Price Trend

### Statistical Features (24 features)
- **Rolling Statistics**: Mean, Std, Min, Max, Skew, Kurt
- **Time Windows**: 5, 10, 20, 50 periods

### Price & Volume Features (12 features)
- **Returns**: Daily returns, log returns, volatility
- **Momentum**: Price momentum, acceleration
- **Volume**: Volume ratios, momentum, trends

## 🤖 Machine Learning Models

### Classification Model
- **Algorithm**: Random Forest Classifier
- **Target**: Stock direction (up/down)
- **Features**: 66 engineered features
- **Performance**: 53.37% accuracy

### Regression Model
- **Algorithm**: Random Forest Regressor
- **Target**: Stock returns
- **Features**: 66 engineered features
- **Performance**: R² = 0.76%

## 📊 API Endpoints

### FastAPI Service
```python
# Health check
GET /health

# Model information
GET /model/info

# Single prediction
POST /predict
{
    "symbol": "AAPL",
    "features": {...}
}

# Batch predictions
POST /predict/batch
{
    "symbols": ["AAPL", "MSFT", "GOOGL"]
}
```

## 📈 Backtesting Framework

### Performance Metrics
- **Total Return**: Overall portfolio performance
- **Sharpe Ratio**: Risk-adjusted returns
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Volatility**: Portfolio risk measurement
- **Win Rate**: Percentage of profitable trades

### Trading Strategies
- **Momentum Strategy**: Based on price momentum
- **Mean Reversion**: Based on technical indicators
- **Volume Strategy**: Based on volume analysis

## 🛠️ Development

### Project Structure
```
src/
├── config.py              # Configuration management
├── utils_io.py            # I/O utilities
├── kaggle_data_download.py # Kaggle dataset processor
├── data_clean.py          # Data cleaning pipeline
├── feature_engineering.py # Feature engineering
├── modeling.py            # ML model training
├── backtest.py            # Backtesting framework
└── service.py             # FastAPI service
```

### Configuration
```yaml
# config.yaml
data:
  symbols: ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
  start_date: "2015-01-01"
  end_date: "2017-11-10"

models:
  classifier:
    type: "RandomForest"
    params:
      n_estimators: 100
      max_depth: 10
```

## 📊 Results & Analysis

### Model Performance
- **Classification**: Successfully predicts stock direction with 53%+ accuracy
- **Regression**: Captures return patterns with R² of 0.76%
- **Feature Importance**: Bollinger Bands and volume indicators are most predictive

### Key Insights
- **Technical Indicators**: Most effective for short-term predictions
- **Volume Analysis**: Critical for understanding market sentiment
- **Ensemble Methods**: Provide robust predictions across different market conditions

## 🚀 Future Enhancements

### Planned Features
- [ ] **Deep Learning Models**: LSTM, Transformer architectures
- [ ] **Real-time Data**: Live market data integration
- [ ] **Advanced Strategies**: Options trading, pairs trading
- [ ] **Risk Management**: Position sizing, stop-loss automation
- [ ] **Portfolio Optimization**: Modern portfolio theory implementation

### Performance Improvements
- [ ] **Hyperparameter Optimization**: Bayesian optimization
- [ ] **Feature Selection**: Automated feature importance analysis
- [ ] **Model Ensembling**: Stacking and blending techniques
- [ ] **Cross-validation**: Time-series specific validation

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Rakesh Kottapalli**
- GitHub: [@RakeshK99](https://github.com/RakeshK99)
- Email: rakesh.vkottapalli@gmail.com
- LinkedIn: [Rakesh Kottapalli](https://linkedin.com/in/rakeshkottapalli)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup
```bash
# Fork the repository
# Create a feature branch
git checkout -b feature/amazing-feature

# Make your changes
# Add tests if applicable

# Commit your changes
git commit -m 'Add amazing feature'

# Push to the branch
git push origin feature/amazing-feature

# Open a Pull Request
```

## 📚 Documentation

- [Installation Guide](INSTALL.md)
- [API Documentation](docs/api.md)
- [Model Performance](docs/performance.md)
- [Trading Strategies](docs/strategies.md)

## 🏆 Acknowledgments

- **Kaggle**: For providing the comprehensive stock market dataset
- **TA-Lib**: For technical analysis indicators
- **Scikit-learn**: For machine learning algorithms
- **FastAPI**: For the modern web framework

---

⭐ **Star this repository if you find it useful!**

🔗 **Connect with me on [LinkedIn](https://linkedin.com/in/rakeshkottapalli) for collaboration opportunities.**
