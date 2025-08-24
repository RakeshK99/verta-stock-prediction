"""
Utility functions for I/O operations and data handling.
"""

import os
import pickle
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from loguru import logger
import json


def save_pickle(obj: Any, filepath: str) -> None:
    """Save object to pickle file."""
    try:
        with open(filepath, 'wb') as f:
            pickle.dump(obj, f)
        logger.info(f"Saved object to {filepath}")
    except Exception as e:
        logger.error(f"Error saving pickle file {filepath}: {e}")
        raise


def load_pickle(filepath: str) -> Any:
    """Load object from pickle file."""
    try:
        with open(filepath, 'rb') as f:
            obj = pickle.load(f)
        logger.info(f"Loaded object from {filepath}")
        return obj
    except Exception as e:
        logger.error(f"Error loading pickle file {filepath}: {e}")
        raise


def save_joblib(obj: Any, filepath: str) -> None:
    """Save object using joblib (better for large numpy arrays)."""
    try:
        joblib.dump(obj, filepath)
        logger.info(f"Saved object to {filepath}")
    except Exception as e:
        logger.error(f"Error saving joblib file {filepath}: {e}")
        raise


def load_joblib(filepath: str) -> Any:
    """Load object using joblib."""
    try:
        obj = joblib.load(filepath)
        logger.info(f"Loaded object from {filepath}")
        return obj
    except Exception as e:
        logger.error(f"Error loading joblib file {filepath}: {e}")
        raise


def save_csv(df: pd.DataFrame, filepath: str, **kwargs) -> None:
    """Save DataFrame to CSV file."""
    try:
        df.to_csv(filepath, **kwargs)
        logger.info(f"Saved DataFrame to {filepath}")
    except Exception as e:
        logger.error(f"Error saving CSV file {filepath}: {e}")
        raise


def load_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """Load DataFrame from CSV file."""
    try:
        df = pd.read_csv(filepath, **kwargs)
        logger.info(f"Loaded DataFrame from {filepath}")
        return df
    except Exception as e:
        logger.error(f"Error loading CSV file {filepath}: {e}")
        raise


def save_parquet(df: pd.DataFrame, filepath: str, **kwargs) -> None:
    """Save DataFrame to Parquet file."""
    try:
        df.to_parquet(filepath, **kwargs)
        logger.info(f"Saved DataFrame to {filepath}")
    except Exception as e:
        logger.error(f"Error saving Parquet file {filepath}: {e}")
        raise


def load_parquet(filepath: str, **kwargs) -> pd.DataFrame:
    """Load DataFrame from Parquet file."""
    try:
        df = pd.read_parquet(filepath, **kwargs)
        logger.info(f"Loaded DataFrame from {filepath}")
        return df
    except Exception as e:
        logger.error(f"Error loading Parquet file {filepath}: {e}")
        raise


def save_json(data: Dict[str, Any], filepath: str, **kwargs) -> None:
    """Save dictionary to JSON file."""
    try:
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, **kwargs)
        logger.info(f"Saved JSON to {filepath}")
    except Exception as e:
        logger.error(f"Error saving JSON file {filepath}: {e}")
        raise


def load_json(filepath: str) -> Dict[str, Any]:
    """Load dictionary from JSON file."""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        logger.info(f"Loaded JSON from {filepath}")
        return data
    except Exception as e:
        logger.error(f"Error loading JSON file {filepath}: {e}")
        raise


def ensure_directory(directory: str) -> None:
    """Ensure directory exists, create if it doesn't."""
    Path(directory).mkdir(parents=True, exist_ok=True)


def get_file_extension(filepath: str) -> str:
    """Get file extension from filepath."""
    return Path(filepath).suffix.lower()


def list_files(directory: str, pattern: str = "*") -> List[str]:
    """List files in directory matching pattern."""
    directory_path = Path(directory)
    if not directory_path.exists():
        return []
    
    files = list(directory_path.glob(pattern))
    return [str(f) for f in files if f.is_file()]


def get_file_size(filepath: str) -> int:
    """Get file size in bytes."""
    return Path(filepath).stat().st_size


def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format."""
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f}{size_names[i]}"


def validate_dataframe(df: pd.DataFrame, required_columns: List[str] = None) -> bool:
    """Validate DataFrame structure and content."""
    if df is None or df.empty:
        logger.error("DataFrame is None or empty")
        return False
    
    if required_columns:
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            return False
    
    # Check for infinite values
    if np.isinf(df.select_dtypes(include=[np.number])).any().any():
        logger.warning("DataFrame contains infinite values")
    
    # Check for NaN values
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        logger.warning(f"DataFrame contains {nan_count} NaN values")
    
    return True


def create_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Create a summary of DataFrame statistics."""
    summary = {
        'shape': df.shape,
        'dtypes': df.dtypes.to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum(),
        'null_counts': df.isnull().sum().to_dict(),
        'numeric_stats': {}
    }
    
    # Add numeric statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        summary['numeric_stats'][col] = {
            'mean': df[col].mean(),
            'std': df[col].std(),
            'min': df[col].min(),
            'max': df[col].max(),
            'median': df[col].median()
        }
    
    return summary


def save_data_summary(df: pd.DataFrame, filepath: str) -> None:
    """Save DataFrame summary to JSON file."""
    summary = create_data_summary(df)
    save_json(summary, filepath)
