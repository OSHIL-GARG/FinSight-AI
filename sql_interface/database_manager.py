"""
SQLite Database Manager

Loads the processed Parquet data into SQLite (data/financial_data.db) and offers
simple, SAFE query methods (always parameterised, never string-built SQL).

Run:  python sql_interface/database_manager.py
"""

import os
import sqlite3
import sys
from contextlib import contextmanager

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DATABASE_PATH, PROCESSED_PARQUET_PATH, get_logger  # noqa: E402

logger = get_logger("database")

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS stock_data (
    ticker TEXT NOT NULL,
    date DATETIME NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume INTEGER,
    ma_7 REAL,
    ma_30 REAL,
    ma_90 REAL,
    rsi REAL,
    volatility REAL,
    daily_return REAL,
    sharpe_ratio REAL,
    PRIMARY KEY (ticker, date)
);
"""
CREATE_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_stock_ticker_date ON stock_data (ticker, date);"

DB_COLUMNS = [
    "ticker", "date", "open", "high", "low", "close", "volume",
    "ma_7", "ma_30", "ma_90", "rsi", "volatility", "daily_return", "sharpe_ratio",
]


class DatabaseManager:
    """Small wrapper around a SQLite database file."""

    def __init__(self, db_path=None):
        self.db_path = db_path or DATABASE_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    @contextmanager
    def _connect(self):
        """Open a connection and ALWAYS close it (avoids 'database is locked')."""
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --------------------------------------------------------------- schema
    def create_tables(self):
        with self._connect() as conn:
            conn.execute(CREATE_TABLE_SQL)
            conn.execute(CREATE_INDEX_SQL)

    def exists(self):
        """True if the database file exists and has data."""
        if not os.path.exists(self.db_path):
            return False
        try:
            return self.count_rows() > 0
        except sqlite3.Error:
            return False

    # ----------------------------------------------------------------- load
    def load_from_parquet(self, parquet_path=None):
        """Replace the table contents with the data from the Parquet folder. Returns row count."""
        parquet_path = parquet_path or PROCESSED_PARQUET_PATH
        if not os.path.exists(parquet_path):
            raise FileNotFoundError(f"{parquet_path} not found. Run preprocessing first.")
        if os.path.isdir(parquet_path) and not any(
                f.endswith(".parquet") for f in os.listdir(parquet_path)):
            raise ValueError(
                f"{parquet_path} is an empty folder (an earlier preprocessing run failed). "
                "Run preprocessing again (menu option 2).")
        df = pd.read_parquet(parquet_path)
        if df.empty:
            raise ValueError("The processed data file is empty. Run preprocessing again (option 2).")
        return self.load_dataframe(df)

    def load_dataframe(self, df):
        """Load a pandas DataFrame (with the processed column names) into SQLite."""
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        missing = [c for c in DB_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Processed data is missing columns {missing}. Run preprocessing again (option 2).")
        df = df[DB_COLUMNS]
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["volume"] = df["volume"].round().astype("int64")
        df = df.drop_duplicates(subset=["ticker", "date"])

        self.create_tables()
        with self._connect() as conn:
            conn.execute("DELETE FROM stock_data")
            df.to_sql("stock_data", conn, if_exists="append", index=False)
        logger.info("Loaded %d rows into %s", len(df), self.db_path)
        return len(df)

    # ---------------------------------------------------------------- query
    def _read(self, sql, params=()):
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def count_rows(self):
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM stock_data").fetchone()[0]

    def get_tickers(self):
        df = self._read("SELECT DISTINCT ticker FROM stock_data ORDER BY ticker")
        return df["ticker"].tolist()

    def get_stock_data(self, ticker, days=None):
        """Return rows for one ticker in date order. `days` = only the most recent N rows."""
        ticker = str(ticker).upper().strip()
        if days is not None:
            days = max(1, int(days))
            df = self._read(
                "SELECT * FROM stock_data WHERE ticker = ? ORDER BY date DESC LIMIT ?",
                (ticker, days),
            ).iloc[::-1]
        else:
            df = self._read("SELECT * FROM stock_data WHERE ticker = ? ORDER BY date", (ticker,))
        df = df.reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def get_latest_prices(self):
        """Latest row per ticker, plus the change versus the previous trading day."""
        sql = """
            SELECT s.ticker, s.date, s.close, s.volume, s.rsi, s.daily_return
            FROM stock_data s
            JOIN (SELECT ticker, MAX(date) AS max_date FROM stock_data GROUP BY ticker) m
              ON s.ticker = m.ticker AND s.date = m.max_date
            ORDER BY s.ticker
        """
        df = self._read(sql)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def get_date_range(self):
        df = self._read("SELECT MIN(date) AS start, MAX(date) AS end FROM stock_data")
        return df.loc[0, "start"], df.loc[0, "end"]


def run_database_setup():
    """Create the database from the Parquet file and print a quick check."""
    print("=" * 60)
    print("SQLITE DATABASE SETUP")
    print("=" * 60)
    db = DatabaseManager()
    rows = db.load_from_parquet()
    print(f"\nLoaded {rows} rows into {db.db_path}")
    print("Tickers:", db.get_tickers())
    print("Date range:", db.get_date_range())
    print("\nLatest prices:")
    print(db.get_latest_prices().to_string(index=False))
    return db


if __name__ == "__main__":
    run_database_setup()
