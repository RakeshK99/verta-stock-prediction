"""
Configuration management for Verta project.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class DataConfig:
    """Data configuration settings."""
    raw_dir: str
    interim_dir: str
    features_dir: str
    symbols: List[str]
    start_date: str
    end_date: str


@dataclass
class FeatureConfig:
    """Feature engineering configuration."""
    technical_indicators: List[str]
    rolling_windows: List[int]
    rolling_stats: List[str]
    price_features: List[str]
    volume_features: List[str]


@dataclass
class ModelConfig:
    """Model configuration settings."""
    classifier: Dict[str, Any]
    regressor: Dict[str, Any]
    train_test_split: float
    validation_split: float
    random_state: int


@dataclass
class BacktestConfig:
    """Backtesting configuration."""
    initial_capital: float
    transaction_cost_pct: float
    slippage_pct: float
    position_size_pct: float
    stop_loss_pct: float
    take_profit_pct: float
    strategy: Dict[str, Any]


@dataclass
class APIConfig:
    """API configuration."""
    host: str
    port: int
    debug: bool
    workers: int


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str
    file: str
    format: str


@dataclass
class MetricsConfig:
    """Performance metrics configuration."""
    classification: List[str]
    regression: List[str]
    trading: List[str]


class Config:
    """Main configuration class."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize configuration from YAML file."""
        self.config_path = Path(config_path)
        self._load_config()
        self._setup_directories()
    
    def _load_config(self):
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config_data = yaml.safe_load(f)
        
        # Parse configuration sections
        self.data = DataConfig(**config_data['data'])
        self.features = FeatureConfig(**config_data['features'])
        self.models = ModelConfig(**config_data['models'])
        self.backtest = BacktestConfig(**config_data['backtest'])
        self.api = APIConfig(**config_data['api'])
        self.logging = LoggingConfig(**config_data['logging'])
        self.metrics = MetricsConfig(**config_data['metrics'])
    
    def _setup_directories(self):
        """Create necessary directories if they don't exist."""
        directories = [
            self.data.raw_dir,
            self.data.interim_dir,
            self.data.features_dir,
            "models",
            "logs"
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def get_model_path(self, model_type: str) -> str:
        """Get model file path."""
        return f"models/{model_type}.pkl"
    
    def get_data_path(self, data_type: str, filename: str = None) -> str:
        """Get data file path."""
        base_path = getattr(self.data, f"{data_type}_dir")
        if filename:
            return os.path.join(base_path, filename)
        return base_path
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'data': self.data.__dict__,
            'features': self.features.__dict__,
            'models': self.models.__dict__,
            'backtest': self.backtest.__dict__,
            'api': self.api.__dict__,
            'logging': self.logging.__dict__,
            'metrics': self.metrics.__dict__
        }


# Global configuration instance
config = Config()
