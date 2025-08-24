"""
FastAPI service for stock prediction inference.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
import yfinance as yf
from loguru import logger
import os
import joblib

from .config import config
from .modeling import StockPredictor
from .feature_engineering import FeatureEngineer
from .data_clean import DataCleaner


# Pydantic models for API requests/responses
class PredictionRequest(BaseModel):
    symbol: str = Field(..., description="Stock symbol (e.g., AAPL)")
    date: Optional[str] = Field(None, description="Date for prediction (YYYY-MM-DD)")
    
class PredictionResponse(BaseModel):
    symbol: str
    date: str
    prediction_date: str
    direction: int
    direction_probability: float
    predicted_return: float
    confidence: str
    features_used: int
    model_version: str

class BatchPredictionRequest(BaseModel):
    symbols: List[str] = Field(..., description="List of stock symbols")
    date: Optional[str] = Field(None, description="Date for prediction (YYYY-MM-DD)")

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_predictions: int
    processing_time: float

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    model_version: str
    timestamp: str

class ModelInfoResponse(BaseModel):
    classifier_type: str
    regressor_type: str
    feature_count: int
    training_date: str
    performance_metrics: Dict[str, Any]


# Initialize FastAPI app
app = FastAPI(
    title="Verta Stock Prediction API",
    description="API for predicting stock direction and returns using machine learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
predictor = None
feature_engineer = None
data_cleaner = None


@app.on_event("startup")
async def startup_event():
    """Initialize models and services on startup."""
    global predictor, feature_engineer, data_cleaner
    
    logger.info("Starting Verta Stock Prediction API")
    
    try:
        # Initialize predictor and load models
        predictor = StockPredictor()
        predictor.load_models()
        
        # Initialize other components
        feature_engineer = FeatureEngineer()
        data_cleaner = DataCleaner()
        
        logger.info("API startup completed successfully")
        
    except Exception as e:
        logger.error(f"Error during startup: {e}")
        raise


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "Verta Stock Prediction API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    models_loaded = (
        predictor is not None and 
        predictor.classifier is not None and 
        predictor.regressor is not None
    )
    
    return HealthResponse(
        status="healthy" if models_loaded else "unhealthy",
        models_loaded=models_loaded,
        model_version="1.0.0",
        timestamp=datetime.now().isoformat()
    )


@app.get("/model-info", response_model=ModelInfoResponse)
async def get_model_info():
    """Get information about the trained models."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Load model results
        results_file = os.path.join('models', 'model_results.json')
        if os.path.exists(results_file):
            from .utils_io import load_json
            results = load_json(results_file)
            
            classifier_type = results.get('model_config', {}).get('classifier', {}).get('type', 'Unknown')
            regressor_type = results.get('model_config', {}).get('regressor', {}).get('type', 'Unknown')
            
            # Get feature count from feature matrix
            feature_file = os.path.join(config.data.features_dir, "feature_matrix.parquet")
            if os.path.exists(feature_file):
                df = pd.read_parquet(feature_file)
                feature_count = len([col for col in df.columns if col not in ['date', 'symbol', 'target_direction', 'target_return']])
            else:
                feature_count = 0
            
            return ModelInfoResponse(
                classifier_type=classifier_type,
                regressor_type=regressor_type,
                feature_count=feature_count,
                training_date=datetime.now().strftime("%Y-%m-%d"),
                performance_metrics=results.get('classification', {}).get('metrics', {})
            )
        else:
            raise HTTPException(status_code=404, detail="Model results not found")
            
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving model information")


@app.post("/predict", response_model=PredictionResponse)
async def predict_stock(request: PredictionRequest):
    """
    Predict stock direction and return for a single symbol.
    
    Args:
        request: Prediction request with symbol and optional date
        
    Returns:
        Prediction response with direction, probability, and return
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Get current date if not provided
        prediction_date = request.date or datetime.now().strftime("%Y-%m-%d")
        
        # Download recent data for the symbol
        df = await _get_stock_data(request.symbol, prediction_date)
        
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No data available for {request.symbol}")
        
        # Clean and engineer features
        df_clean = data_cleaner.clean_data(df)
        df_features = feature_engineer.engineer_features_from_data(df_clean)
        
        if df_features.empty:
            raise HTTPException(status_code=500, detail="Feature engineering failed")
        
        # Prepare features for prediction
        exclude_columns = ['date', 'symbol', 'target_direction', 'target_return', 
                          'target_direction_5d', 'target_return_5d']
        feature_columns = [col for col in df_features.columns if col not in exclude_columns]
        
        X = df_features[feature_columns].iloc[-1:].copy()  # Get latest data point
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.mean())
        
        # Make predictions
        predictions = predictor.predict(X)
        
        # Determine confidence level
        direction_prob = predictions['direction_proba'][0]
        if direction_prob > 0.7:
            confidence = "high"
        elif direction_prob > 0.6:
            confidence = "medium"
        else:
            confidence = "low"
        
        return PredictionResponse(
            symbol=request.symbol,
            date=prediction_date,
            prediction_date=datetime.now().strftime("%Y-%m-%d"),
            direction=int(predictions['direction'][0]),
            direction_probability=float(direction_prob),
            predicted_return=float(predictions['return'][0]),
            confidence=confidence,
            features_used=len(feature_columns),
            model_version="1.0.0"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error making prediction for {request.symbol}: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post("/predict-batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict stock direction and return for multiple symbols.
    
    Args:
        request: Batch prediction request with list of symbols
        
    Returns:
        Batch prediction response with predictions for all symbols
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    import time
    start_time = time.time()
    
    try:
        predictions = []
        
        for symbol in request.symbols:
            try:
                # Get prediction for each symbol
                pred_request = PredictionRequest(symbol=symbol, date=request.date)
                pred_response = await predict_stock(pred_request)
                predictions.append(pred_response)
                
            except Exception as e:
                logger.warning(f"Failed to predict for {symbol}: {e}")
                # Continue with other symbols
                continue
        
        processing_time = time.time() - start_time
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_predictions=len(predictions),
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {e}")
        raise HTTPException(status_code=500, detail="Batch prediction failed")


@app.get("/symbols")
async def get_available_symbols():
    """Get list of available stock symbols."""
    try:
        # Return configured symbols
        return {
            "symbols": config.data.symbols,
            "total": len(config.data.symbols)
        }
    except Exception as e:
        logger.error(f"Error getting symbols: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving symbols")


async def _get_stock_data(symbol: str, end_date: str) -> pd.DataFrame:
    """
    Get stock data for prediction.
    
    Args:
        symbol: Stock symbol
        end_date: End date for data
        
    Returns:
        DataFrame with stock data
    """
    try:
        # Calculate start date (get enough data for feature engineering)
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=300)  # Get 300 days of data
        
        # Download data using yfinance
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start_dt, end=end_dt)
        
        if df.empty:
            return pd.DataFrame()
        
        # Reset index and rename columns
        df = df.reset_index()
        df.columns = [col.lower() for col in df.columns]
        df['symbol'] = symbol
        
        return df
        
    except Exception as e:
        logger.error(f"Error downloading data for {symbol}: {e}")
        return pd.DataFrame()


# Add method to FeatureEngineer for single symbol processing
def engineer_features_from_data(self, df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features from a single symbol's data.
    
    Args:
        df: DataFrame with OHLCV data for a single symbol
        
    Returns:
        DataFrame with engineered features
    """
    if df.empty:
        return df
    
    # Add technical indicators
    df = self.add_technical_indicators(df)
    
    # Add rolling statistics
    df = self.add_rolling_statistics(df)
    
    # Add price features
    df = self.add_price_features(df)
    
    # Add volume features
    df = self.add_volume_features(df)
    
    # Handle missing values
    df = self.handle_missing_values(df)
    
    return df


# Add the method to FeatureEngineer class
FeatureEngineer.engineer_features_from_data = engineer_features_from_data


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.service:app",
        host=config.api.host,
        port=config.api.port,
        reload=config.api.debug,
        workers=config.api.workers
    )
