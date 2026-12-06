"""
Stock Data Downloader (Yahoo Finance)

Downloads ~5 years of daily OHLCV data for each ticker, validates it and saves
one CSV per ticker:  data/stock_data/{TICKER}_stock_data.csv
Columns: Ticker, Date, Open, High, Low, Close, Volume

Run:  python data_collection/stock_downloader.py
"""

import json
import os
import sys
import time
from datetime import datetime

import pandas as pd
import yfinance as yf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (  # noqa: E402
    DATA_SOURCE_PATH, DEFAULT_START_DATE, DEFAULT_TICKERS, MAX_DAILY_CHANGE,
    MIN_ROWS_REQUIRED, STOCK_DATA_DIR, get_logger,
)

logger = get_logger("stock_downloader")

COLUMNS = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]


def write_data_source(source):
    """Remember where the data came from ('yahoo' or 'synthetic') (informational only)."""
    os.makedirs(os.path.dirname(DATA_SOURCE_PATH), exist_ok=True)
    with open(DATA_SOURCE_PATH, "w") as f:
        json.dump({"source": source, "created": datetime.now().isoformat(timespec="seconds")}, f)


class StockDownloader:
    """Downloads historical stock data from Yahoo Finance."""

    def __init__(self, tickers=None, start_date=None, end_date=None, retries=3):
        self.tickers = [t.upper() for t in (tickers or DEFAULT_TICKERS)]
        self.start_date = start_date or DEFAULT_START_DATE
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.retries = retries
        os.makedirs(STOCK_DATA_DIR, exist_ok=True)

    def download_stock_data(self, ticker):
        """Download one ticker. Returns a DataFrame [Ticker, Date, Open, High, Low, Close, Volume].

        Raises ValueError if Yahoo returns no data.
        """
        print(f"Downloading {ticker}...")
        last_error = None
        for attempt in range(1, self.retries + 1):
            try:
                raw = yf.Ticker(ticker).history(
                    start=self.start_date, end=self.end_date, auto_adjust=True
                )
                if raw is None or raw.empty:
                    raise ValueError(f"No data returned for {ticker}")
                df = raw.reset_index()
                # Dates come with a timezone; keep only the calendar date.
                df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
                df["Ticker"] = ticker
                df = df[COLUMNS].dropna(subset=["Close"]).sort_values("Date")
                df = df.drop_duplicates(subset="Date").reset_index(drop=True)
                print(f"  Downloaded {len(df)} rows for {ticker}")
                return df
            except Exception as error:  # network errors, empty data, bad symbol...
                last_error = error
                logger.warning("Attempt %d/%d for %s failed: %s", attempt, self.retries, ticker, error)
                time.sleep(1.5 * attempt)
        raise ValueError(f"Could not download {ticker}: {last_error}")

    def download_all(self):
        """Download every ticker. Failures are logged and skipped. Returns {ticker: DataFrame}."""
        stock_data = {}
        for ticker in self.tickers:
            try:
                stock_data[ticker] = self.download_stock_data(ticker)
            except Exception as error:
                logger.error("Skipping %s: %s", ticker, error)
        return stock_data

    def save_to_csv(self, stock_data):
        """Save each DataFrame as {ticker}_stock_data.csv. Returns the list of file paths."""
        paths = []
        for ticker, df in stock_data.items():
            filepath = os.path.join(STOCK_DATA_DIR, f"{ticker}_stock_data.csv")
            df.to_csv(filepath, index=False)
            paths.append(filepath)
            print(f"  Saved {filepath}")
        return paths

    def validate_data(self, stock_data):
        """Check data quality. Returns True only if every ticker passes all checks."""
        return len(validate_frames(stock_data)) == 0


def validate_frames(stock_data):
    """Return a list of human-readable problems found in {ticker: DataFrame} (empty = all good)."""
    problems = []
    if not stock_data:
        return ["No data to validate."]
    for ticker, df in stock_data.items():
        if len(df) < MIN_ROWS_REQUIRED:
            problems.append(f"{ticker}: only {len(df)} rows (need {MIN_ROWS_REQUIRED}+)")
        critical = ["Date"] + PRICE_COLUMNS + ["Volume"]
        missing = [c for c in critical if c not in df.columns or df[c].isna().any()]
        if missing:
            problems.append(f"{ticker}: missing values/columns in {missing}")
            continue
        if df["Date"].duplicated().any():
            problems.append(f"{ticker}: duplicate dates")
        if (df[PRICE_COLUMNS] <= 0).any().any():
            problems.append(f"{ticker}: non-positive prices")
        biggest = df["Close"].pct_change().abs().max()
        if pd.notna(biggest) and biggest > MAX_DAILY_CHANGE:
            problems.append(f"{ticker}: extreme daily change of {biggest:.0%}")
    return problems


def run_data_collection(tickers=None):
    """Download -> validate -> save -> summary. Returns {ticker: DataFrame}."""
    print("=" * 60)
    print("STOCK DATA COLLECTION")
    print("=" * 60)

    downloader = StockDownloader(tickers=tickers)
    stock_data = downloader.download_all()
    if not stock_data:
        raise RuntimeError(
            "No data could be downloaded. Check your internet connection, or run "
            "'python main.py' and choose 'Generate sample data' to continue offline."
        )

    problems = validate_frames(stock_data)
    if problems:
        print("\nValidation warnings:")
        for p in problems:
            print("  -", p)
    else:
        print("\nValidation passed.")

    downloader.save_to_csv(stock_data)
    write_data_source("yahoo")

    print("\nSummary")
    for ticker, df in stock_data.items():
        print(f"  {ticker}: {len(df)} rows, {df['Date'].min().date()} -> {df['Date'].max().date()}")
    return stock_data


if __name__ == "__main__":
    run_data_collection()
