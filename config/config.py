"""
Central configuration for the AI-Powered Financial Analysis Platform.

Every other file imports its settings from here, so paths, tickers and model
hyper-parameters are defined in ONE place.

Secrets/host settings are read from a .env file (see .env.example).
Run `python config/config.py` to print and validate the configuration.
"""

import logging
import os
from datetime import datetime, timedelta

from dotenv import load_dotenv

# ----------------------------------------------------------------------------
# PROJECT PATHS
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DATA_DIR = os.path.join(BASE_DIR, "data")
STOCK_DATA_DIR = os.path.join(DATA_DIR, "stock_data")          # raw CSV files
PROCESSED_DATA_DIR = DATA_DIR                                   # folder that holds the parquet
PROCESSED_PARQUET_PATH = os.path.join(DATA_DIR, "processed_stocks.parquet")
DATABASE_PATH = os.path.join(DATA_DIR, "financial_data.db")     # SQLite file
MODEL_DIR = os.path.join(DATA_DIR, "models")
FORECASTER_MODEL_PATH = os.path.join(MODEL_DIR, "spark_gbt_forecaster.model")   # one file
FORECASTER_METRICS_PATH = os.path.join(MODEL_DIR, "forecaster_metrics.json")
CLASSIFIER_MODEL_PATH = os.path.join(MODEL_DIR, "investment_classifier.joblib")
CLASSIFIER_METRICS_PATH = os.path.join(MODEL_DIR, "classifier_metrics.json")
DATA_SOURCE_PATH = os.path.join(DATA_DIR, "data_source.json")   # "yahoo" or "synthetic"

# ----------------------------------------------------------------------------
# DATA COLLECTION
# ----------------------------------------------------------------------------
_default_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
DEFAULT_TICKERS = [
    t.strip().upper()
    for t in os.getenv("TICKERS", ",".join(_default_tickers)).split(",")
    if t.strip()
]
COMPANY_NAMES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet (Google)",
    "AMZN": "Amazon",
    "TSLA": "Tesla",
}
# 5 years of history, counted back from today (can be overridden in .env)
DEFAULT_START_DATE = os.getenv(
    "START_DATE", (datetime.now() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
)
MIN_ROWS_REQUIRED = 200
MAX_DAILY_CHANGE = 0.5          # a >50% one-day move is flagged as suspicious

# ----------------------------------------------------------------------------
# FEATURE ENGINEERING (PySpark)
# ----------------------------------------------------------------------------
MA_WINDOWS = [7, 30, 90]
RSI_WINDOW = 14
VOLATILITY_WINDOW = 30
PROCESSED_COLUMNS = [
    "Ticker", "Date", "Open", "High", "Low", "Close", "Volume",
    "MA_7", "MA_30", "MA_90", "RSI", "Volatility", "Daily_Return", "Sharpe_Ratio",
]

# ----------------------------------------------------------------------------
# SPARK
# ----------------------------------------------------------------------------
SPARK_DRIVER_MEMORY = os.getenv("SPARK_DRIVER_MEMORY", "4g")
SPARK_EXECUTOR_MEMORY = os.getenv("SPARK_EXECUTOR_MEMORY", SPARK_DRIVER_MEMORY)

# ----------------------------------------------------------------------------
# FORECASTER (Spark MLlib GBT)
# ----------------------------------------------------------------------------
LOOKBACK_DAYS = 30              # 30 lags for each of Close/Open/High/Low/Volume = 150 features
FORECAST_DAYS = 7               # default number of days the chatbot forecasts
LAG_BASE_COLUMNS = ["Close", "Open", "High", "Low", "Volume"]
GBT_MAX_ITER = 100
GBT_MAX_DEPTH = 6
GBT_LEARNING_RATE = 0.1
GBT_SUBSAMPLING_RATE = 0.8
TRAIN_FRACTION = 0.8            # chronological split: first 80% of dates = train
VAL_FRACTION = 0.1              # next 10% = validation, last 10% = test
RANDOM_SEED = 42

# ----------------------------------------------------------------------------
# CLASSIFIER (Random Forest)
# ----------------------------------------------------------------------------
CLASSIFIER_WINDOW = 90          # trailing days used to compute the 17 features
CLASSIFIER_STEP = 5             # create one training snapshot every 5 trading days
RF_N_ESTIMATORS = 100
HIGH_SCORE_THRESHOLD = 7.0
MEDIUM_SCORE_THRESHOLD = 4.0

# ----------------------------------------------------------------------------
# LLM (Ollama)
# ----------------------------------------------------------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = 60

# ----------------------------------------------------------------------------
# APP
# ----------------------------------------------------------------------------
CHATBOT_PORT = 8502
DASHBOARD_PORT = 8501
ASSISTANT_NAME = "FinSight AI"
DISCLAIMER = (
    "Educational project only. Forecasts are statistical estimates, not financial advice."
)

# ----------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def get_logger(name):
    """Return a logger with a consistent format (used by every module)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(LOG_LEVEL)
        logger.propagate = False
    return logger


def validate_config():
    """Check that the settings are sensible. Returns a list of problems (empty = OK)."""
    problems = []
    if not DEFAULT_TICKERS:
        problems.append("No tickers configured.")
    if TRAIN_FRACTION + VAL_FRACTION >= 1:
        problems.append("TRAIN_FRACTION + VAL_FRACTION must be less than 1.")
    if LOOKBACK_DAYS < 1:
        problems.append("LOOKBACK_DAYS must be at least 1.")
    return problems


if __name__ == "__main__":
    print("Project root :", BASE_DIR)
    print("Tickers      :", DEFAULT_TICKERS)
    print("Start date   :", DEFAULT_START_DATE)
    print("Data folder  :", DATA_DIR)
    print("Ollama       :", OLLAMA_HOST, "model =", OLLAMA_MODEL)
    issues = validate_config()
    print("Configuration validated!" if not issues else f"Problems: {issues}")
