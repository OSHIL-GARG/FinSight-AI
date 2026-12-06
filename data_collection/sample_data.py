"""
Synthetic (fake) stock data generator for OFFLINE demos and automated tests.

IMPORTANT: this data is randomly generated. It is NOT real market data.
Use it only for offline demos and tests.

Run:  python data_collection/sample_data.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DEFAULT_TICKERS, RANDOM_SEED, STOCK_DATA_DIR  # noqa: E402
from data_collection.stock_downloader import write_data_source  # noqa: E402

# (starting price, yearly drift, yearly volatility, typical volume)
PROFILES = {
    "AAPL": (130, 0.15, 0.28, 80_000_000),
    "MSFT": (230, 0.18, 0.27, 28_000_000),
    "GOOGL": (95, 0.12, 0.30, 30_000_000),
    "AMZN": (110, 0.10, 0.35, 60_000_000),
    "TSLA": (210, 0.20, 0.60, 110_000_000),
}


def generate_ticker(ticker, n_days=1254, end_date=None, seed=RANDOM_SEED):
    """Generate one ticker with geometric Brownian motion (a standard random price model)."""
    start_price, drift, vol, base_volume = PROFILES.get(ticker, (100, 0.10, 0.30, 20_000_000))
    rng = np.random.default_rng(seed + sum(ord(c) for c in ticker))
    dates = pd.bdate_range(end=end_date or pd.Timestamp.today().normalize(), periods=n_days)

    daily_mu, daily_sigma = drift / 252, vol / np.sqrt(252)
    returns = rng.normal(daily_mu, daily_sigma, n_days)
    close = start_price * np.exp(np.cumsum(returns))
    open_ = np.concatenate([[start_price], close[:-1]]) * (1 + rng.normal(0, 0.003, n_days))
    spread = np.abs(rng.normal(0.008, 0.004, n_days))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = (base_volume * np.exp(rng.normal(0, 0.25, n_days))).astype(np.int64)

    return pd.DataFrame({
        "Ticker": ticker, "Date": dates,
        "Open": open_.round(2), "High": high.round(2), "Low": low.round(2),
        "Close": close.round(2), "Volume": volume,
    })


def generate_sample_data(tickers=None, n_days=1254, out_dir=None):
    """Create sample CSV files (same format as the real downloader). Returns {ticker: DataFrame}."""
    out_dir = out_dir or STOCK_DATA_DIR
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for ticker in tickers or DEFAULT_TICKERS:
        df = generate_ticker(ticker, n_days)
        df.to_csv(os.path.join(out_dir, f"{ticker}_stock_data.csv"), index=False)
        result[ticker] = df
        print(f"  Generated {len(df)} SAMPLE rows for {ticker}")
    if out_dir == STOCK_DATA_DIR:
        write_data_source("synthetic")
    return result


if __name__ == "__main__":
    print("Generating SYNTHETIC demo data (not real market data)...")
    generate_sample_data()
