"""
PySpark Data Preprocessing and Feature Engineering

Reads the raw CSV files, adds technical indicators with Spark Window functions
and saves the result as Parquet: data/processed_stocks.parquet

Output columns:
Ticker, Date, Open, High, Low, Close, Volume,
MA_7, MA_30, MA_90, RSI, Volatility, Daily_Return, Sharpe_Ratio

Run:  python preprocessing/spark_preprocessor.py
"""

import glob
import os
import shutil
import sys

import pandas as pd

from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType
from pyspark.sql.window import Window

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (  # noqa: E402
    MA_WINDOWS, PROCESSED_COLUMNS, PROCESSED_PARQUET_PATH, RSI_WINDOW,
    STOCK_DATA_DIR, VOLATILITY_WINDOW, get_logger,
)
from utils.spark_session import get_spark, spark_to_pandas  # noqa: E402

logger = get_logger("preprocessor")

CSV_SCHEMA = StructType([
    StructField("Ticker", StringType(), True),
    StructField("Date", DateType(), True),
    StructField("Open", DoubleType(), True),
    StructField("High", DoubleType(), True),
    StructField("Low", DoubleType(), True),
    StructField("Close", DoubleType(), True),
    StructField("Volume", DoubleType(), True),
])


def _ticker_window():
    """Window = one stock at a time, in date order."""
    return Window.partitionBy("Ticker").orderBy("Date")


class SparkPreprocessor:
    """PySpark-based data preprocessing and feature engineering."""

    def __init__(self, spark=None):
        self.spark = spark if spark is not None else get_spark("StockPreprocessing")

    # ------------------------------------------------------------------ load
    def load_csv_files(self, directory=None):
        """Load every *_stock_data.csv file into ONE Spark DataFrame."""
        directory = directory or STOCK_DATA_DIR
        files = sorted(glob.glob(os.path.join(directory, "*_stock_data.csv")))
        if not files:
            raise FileNotFoundError(
                f"No *_stock_data.csv files in {directory}. Run data collection first."
            )
        print(f"\nLoading {len(files)} CSV files from {directory}")
        df = self.spark.read.csv(files, header=True, schema=CSV_SCHEMA, dateFormat="yyyy-MM-dd")
        df = df.withColumn("Ticker", F.upper(F.trim(F.col("Ticker"))))
        # Remove exact duplicate days and make sure every row is usable
        df = df.dropDuplicates(["Ticker", "Date"]).dropna(subset=["Date", "Close"])
        return df

    # ------------------------------------------------------------ indicators
    def calculate_moving_averages(self, df, windows=None):
        """MA_N = average of the last N closing prices (current day included)."""
        windows = windows or MA_WINDOWS
        print(f"\nCalculating moving averages: {windows}")
        for n in windows:
            w = _ticker_window().rowsBetween(-(n - 1), 0)
            df = df.withColumn(f"MA_{n}", F.avg("Close").over(w))
        return df

    def calculate_rsi(self, df, window=RSI_WINDOW):
        """
        RSI = 100 - 100 / (1 + RS),  RS = average gain / average loss over `window` days.
        (Simple-average version, as described in the project brief.)
        """
        print(f"\nCalculating RSI (window={window})...")
        w = _ticker_window()
        roll = _ticker_window().rowsBetween(-(window - 1), 0)

        df = df.withColumn("_change", F.col("Close") - F.lag("Close", 1).over(w))
        df = df.withColumn("_gain", F.when(F.col("_change") > 0, F.col("_change")).otherwise(0.0))
        df = df.withColumn("_loss", F.when(F.col("_change") < 0, -F.col("_change")).otherwise(0.0))
        df = df.withColumn("_avg_gain", F.avg("_gain").over(roll))
        df = df.withColumn("_avg_loss", F.avg("_loss").over(roll))
        df = df.withColumn(
            "RSI",
            F.when(F.col("_change").isNull(), F.lit(None).cast("double"))   # very first day
            .when(F.col("_avg_loss") == 0, F.when(F.col("_avg_gain") == 0, 50.0).otherwise(100.0))
            .otherwise(100.0 - 100.0 / (1.0 + F.col("_avg_gain") / F.col("_avg_loss"))),
        )
        return df.drop("_change", "_gain", "_loss", "_avg_gain", "_avg_loss")

    def calculate_volatility(self, df, window=VOLATILITY_WINDOW):
        """Volatility = standard deviation of the Close price over the last `window` days."""
        print(f"\nCalculating volatility (window={window})...")
        w = _ticker_window().rowsBetween(-(window - 1), 0)
        return df.withColumn("Volatility", F.stddev("Close").over(w))

    def calculate_returns(self, df, window=VOLATILITY_WINDOW):
        """
        Daily_Return  = (Close - previous Close) / previous Close
        Sharpe_Ratio  = mean(Daily_Return) / std(Daily_Return) over a ROLLING window.

        A rolling window (not the whole history) is used so a row never "sees the future".
        """
        print("\nCalculating returns and Sharpe ratio...")
        w = _ticker_window()
        df = df.withColumn("_prev_close", F.lag("Close", 1).over(w))
        df = df.withColumn("Daily_Return", (F.col("Close") - F.col("_prev_close")) / F.col("_prev_close"))
        roll = _ticker_window().rowsBetween(-(window - 1), 0)
        df = df.withColumn("_mean_ret", F.avg("Daily_Return").over(roll))
        df = df.withColumn("_std_ret", F.stddev("Daily_Return").over(roll))
        df = df.withColumn(
            "Sharpe_Ratio",
            F.when(F.col("_std_ret") > 0, F.col("_mean_ret") / F.col("_std_ret")),
        )
        print("  Created Daily_Return and Sharpe_Ratio columns")
        return df.drop("_prev_close", "_mean_ret", "_std_ret")

    # --------------------------------------------------------------- cleaning
    def handle_missing_values(self, df):
        """
        1. Drop rows missing a core price/volume value.
        2. Drop each stock's first day (it has no previous close, so no return/RSI).
        3. Fill the remaining warm-up gaps: Sharpe/Volatility -> 0 (not enough data yet).
        """
        print("\nHandling missing values...")
        before = df.count()
        df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        df = df.dropna(subset=["Daily_Return", "RSI"])
        df = df.fillna({"Sharpe_Ratio": 0.0, "Volatility": 0.0})
        after = df.count()
        print(f"  Rows: {before} -> {after} (dropped {before - after})")
        return df

    # ------------------------------------------------------------------ save
    def save_to_parquet(self, df, output_path=None):
        """
        Save as ONE Parquet file, written with pandas.

        (Spark's own df.write.parquet() needs Hadoop's "winutils" on Windows, so we
        avoid it. The result is the same columnar Parquet format.)
        """
        output_path = output_path or PROCESSED_PARQUET_PATH
        print(f"\nSaving to Parquet: {output_path}")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if os.path.isdir(output_path):          # leftover folder from an older/failed run
            shutil.rmtree(output_path)
        pdf = spark_to_pandas(df)
        pdf["Date"] = pd.to_datetime(pdf["Date"])
        pdf.to_parquet(output_path, index=False)
        print(f"Saved {len(pdf)} processed rows to {output_path}")

    # ---------------------------------------------------------------- pipeline
    def process(self, df):
        """Run every feature step in order and return the final DataFrame."""
        df = self.calculate_moving_averages(df)
        df = self.calculate_rsi(df)
        df = self.calculate_volatility(df)
        df = self.calculate_returns(df)
        df = self.handle_missing_values(df)
        return df.select(*PROCESSED_COLUMNS).orderBy("Ticker", "Date")


def run_preprocessing(spark=None):
    """Main function: load CSVs -> features -> Parquet -> show a sample."""
    print("=" * 60)
    print("PYSPARK DATA PREPROCESSING")
    print("=" * 60)

    preprocessor = SparkPreprocessor(spark)
    raw = preprocessor.load_csv_files()
    processed = preprocessor.process(raw).cache()
    preprocessor.save_to_parquet(processed)

    print("\nSample rows:")
    processed.show(5, truncate=False)
    print("Rows per ticker:")
    processed.groupBy("Ticker").count().orderBy("Ticker").show()
    return processed


if __name__ == "__main__":
    session = get_spark("StockPreprocessing")
    run_preprocessing(session)
    session.stop()
