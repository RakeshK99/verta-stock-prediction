# Verta Installation Guide

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git (for cloning the repository)

## Installation Steps

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Verta
```

### 2. Create Virtual Environment (Recommended)

```bash
# Using venv (Python 3.3+)
python -m venv verta_env

# Activate virtual environment
# On Windows:
verta_env\Scripts\activate

# On macOS/Linux:
source verta_env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python test_setup.py
```

If all tests pass, you should see:
```
🎉 All tests passed! Verta project is ready to use.
```

## Quick Start

After successful installation, you can run the complete pipeline:

```bash
# 1. Download stock data
python scripts/download_data.py

# 2. Clean and engineer features
python scripts/make_features.py

# 3. Train models
python scripts/train.py

# 4. Evaluate models
python scripts/evaluate.py

# 5. Run backtesting
python scripts/backtest.py

# 6. Start the API service
python -m src.service
```

## Configuration

Edit `config.yaml` to customize:
- Stock symbols to analyze
- Date ranges
- Feature engineering parameters
- Model hyperparameters
- Backtesting settings

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Permission errors**: Make sure scripts are executable
   ```bash
   chmod +x scripts/*.py
   ```

3. **Memory issues**: Reduce the number of symbols or date range in `config.yaml`

4. **API rate limits**: Add delays between data downloads or use paid API keys

### Getting Help

- Check the logs in the `logs/` directory
- Review the Jupyter notebooks in `notebooks/`
- Consult the API documentation at `http://localhost:8000/docs` when the service is running

## Development Setup

For development, you may want to install additional packages:

```bash
pip install -r requirements.txt
pip install pytest black flake8 jupyter
```

## Environment Variables

Create a `.env` file (optional) for API keys and other sensitive configuration:

```bash
# Copy example environment file
cp .env.example .env

# Edit with your API keys
nano .env
```

## Next Steps

1. Explore the Jupyter notebooks for detailed analysis
2. Customize the configuration for your specific needs
3. Extend the models with additional features
4. Deploy the API service for production use
