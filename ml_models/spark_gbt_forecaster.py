"""
Spark MLlib Gradient Boosted Trees - stock price forecaster

HOW IT WORKS (simple version)
-----------------------------
* For every trading day we look at the previous 30 days of Close, Open, High,
  Low and Volume  ->  5 x 30 = 150 "lagged" features.
* The model predicts the NEXT day's Close price.
* To forecast several days, we predict one day, add it to the history and
  predict again (iterative forecasting).

DESIGN CHOICES (and why)
------------------------
1. Chronological split: the first 80% of DATES train the model, the next 10%
   validate, the last 10% test. A random split would let the model "peek into
   the future" and make the scores look better than they really are.
2. Scale-free features: every price lag is divided by yesterday's Close (volume
   by its 30-day average) and the target is Close / yesterday's Close. This
   lets ONE model work for cheap and expensive stocks and lets it predict
   prices higher than anything seen in training (trees cannot extrapolate raw
   dollar values).
3. Honest evaluation: metrics are reported in dollars, and compared against a
   naive baseline ("tomorrow's price = today's price"). If the GBT does not
   beat the baseline you will see it.

Run:  python ml_models/spark_gbt_forecaster.py
"""

import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.linalg import Vectors
from pyspark.ml.regression import GBTRegressionModel, GBTRegressor
from pyspark.sql import functions as F
from pyspark.sql.window import Window

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (  # noqa: E402
    DATA_SOURCE_PATH, FORECASTER_METRICS_PATH, FORECASTER_MODEL_PATH, GBT_LEARNING_RATE,
    GBT_MAX_DEPTH, GBT_MAX_ITER, GBT_SUBSAMPLING_RATE, FORECAST_DAYS, LAG_BASE_COLUMNS,
    LOOKBACK_DAYS, PROCESSED_PARQUET_PATH, RANDOM_SEED, TRAIN_FRACTION, VAL_FRACTION,
    get_logger,
)
from utils.spark_session import get_spark, pandas_to_spark, spark_to_pandas  # noqa: E402

logger = get_logger("forecaster")

PRICE_COLUMNS = ["Close", "Open", "High", "Low"]


def feature_column_names(lookback_days=LOOKBACK_DAYS, base_columns=None):
    """['Close_lag_1', ..., 'Close_lag_30', 'Open_lag_1', ...]  (150 names by default)."""
    base_columns = base_columns or LAG_BASE_COLUMNS
    return [f"{c}_lag_{k}" for c in base_columns for k in range(1, lookback_days + 1)]


def build_feature_vector(history, lookback_days=LOOKBACK_DAYS):
    """
    Build the 150 scale-free features from a pandas DataFrame of the most recent days
    (columns Open, High, Low, Close, Volume; oldest row first).

    Returns (feature_list, reference_close). The model predicts a RATIO, so
    predicted_price = ratio * reference_close.
    This function must produce exactly the same numbers as create_lagged_features()
    (there is a unit test that checks this).
    """
    if len(history) < lookback_days:
        raise ValueError(f"Need at least {lookback_days} days of history, got {len(history)}.")
    recent = history.iloc[-lookback_days:]
    ref_close = float(recent["Close"].iloc[-1])
    ref_volume = float(recent["Volume"].mean())
    features = []
    for col in LAG_BASE_COLUMNS:
        newest_first = recent[col].to_numpy(dtype=float)[::-1]          # lag_1 = most recent day
        scale = ref_volume if col == "Volume" else ref_close
        features.extend((newest_first / scale).tolist())
    return features, ref_close


class SparkGBTForecaster:
    """Time-series forecasting with Spark MLlib Gradient Boosted Trees."""

    def __init__(self, spark=None, lookback_days=LOOKBACK_DAYS, forecast_days=FORECAST_DAYS):
        self.spark = spark if spark is not None else get_spark("GBTForecaster")
        self.lookback_days = lookback_days
        self.forecast_days = forecast_days
        self.pipeline_model = None   # full Spark pipeline (only while training)
        self.gbt_model = None        # the trained GBT (used for predictions, saved to disk)
        self.feature_columns = feature_column_names(lookback_days)
        self.metrics = {}
        self.residual_std = 0.02     # typical 1-day error (2%) until real value is known

    # --------------------------------------------------------------- features
    def create_lagged_features(self, df):
        """
        Add the 150 lag features (+ label) to a Spark DataFrame
        with columns [Ticker, Date, Open, High, Low, Close, Volume].
        """
        print(f"Creating {self.lookback_days}-day lagged features...")
        window = Window.partitionBy("Ticker").orderBy("Date")
        base = ["Ticker", "Date"] + LAG_BASE_COLUMNS
        df = df.select(*base)

        # Create lags in BATCHES of 10 and cache each batch - this avoids the
        # StackOverflowError Spark can raise with very long query plans.
        for start in range(1, self.lookback_days + 1, 10):
            end = min(start + 10, self.lookback_days + 1)
            new_cols = [
                F.lag(F.col(c), k).over(window).alias(f"{c}_lag_{k}")
                for c in LAG_BASE_COLUMNS for k in range(start, end)
            ]
            df = df.select("*", *new_cols).cache()
            df.count()  # force Spark to compute and store this batch

        # Drop each stock's first rows that do not have a full lookback
        df = df.dropna(subset=[f"{c}_lag_{self.lookback_days}" for c in LAG_BASE_COLUMNS])

        # Scale-free versions of the lags (see design choice 2 in the file header)
        ref_close = F.col("Close_lag_1")
        vol_cols = [F.col(f"Volume_lag_{k}") for k in range(1, self.lookback_days + 1)]
        ref_volume = sum(vol_cols[1:], vol_cols[0]) / float(self.lookback_days)
        scaled = []
        for c in LAG_BASE_COLUMNS:
            scale = ref_volume if c == "Volume" else ref_close
            for k in range(1, self.lookback_days + 1):
                scaled.append((F.col(f"{c}_lag_{k}") / scale).alias(f"{c}_lag_{k}"))
        df = df.select(
            "Ticker", "Date", "Close",
            ref_close.alias("ref_close"),
            (F.col("Close") / ref_close).alias("label"),
            *scaled,
        ).cache()
        rows = df.count()
        print(f"Created {len(self.feature_columns)} lagged features for {rows} rows")
        return df

    # --------------------------------------------------------------- training
    def _split_by_date(self, df):
        """Chronological split: oldest 80% of dates -> train, next 10% -> val, last 10% -> test."""
        dates = [r["Date"] for r in df.select("Date").distinct().orderBy("Date").collect()]
        n = len(dates)
        if n < 30:
            raise ValueError("Not enough dates to split the data. Collect more history.")
        cut1 = dates[int(n * TRAIN_FRACTION)]
        cut2 = dates[int(n * (TRAIN_FRACTION + VAL_FRACTION))]
        train = df.filter(F.col("Date") < cut1)
        val = df.filter((F.col("Date") >= cut1) & (F.col("Date") < cut2))
        test = df.filter(F.col("Date") >= cut2)
        return train, val, test, {"train_end": str(cut1), "val_end": str(cut2)}

    @staticmethod
    def _evaluate(pred_df, prediction_col):
        """Dollar-based metrics: RMSE, MAE, R2 and mean % error."""
        out = {}
        for name in ("rmse", "mae", "r2"):
            evaluator = RegressionEvaluator(
                labelCol="Close", predictionCol=prediction_col, metricName=name
            )
            out[name] = float(evaluator.evaluate(pred_df))
        mape = pred_df.select(
            F.avg(F.abs(F.col("Close") - F.col(prediction_col)) / F.col("Close")).alias("m")
        ).first()["m"]
        out["mape_pct"] = float(mape) * 100.0
        return out

    def _score(self, df):
        """Predict on df and return (prediction DataFrame with 'price_pred', metrics dict)."""
        pred = self.pipeline_model.transform(df)
        pred = pred.withColumn("price_pred", F.col("prediction") * F.col("ref_close"))
        metrics = self._evaluate(pred, "price_pred")
        # Naive baseline: predict that tomorrow's close = today's close
        baseline = self._evaluate(pred.withColumn("naive_pred", F.col("ref_close")), "naive_pred")
        metrics["baseline"] = baseline
        direction = pred.select(
            F.avg(
                (F.signum(F.col("price_pred") - F.col("ref_close"))
                 == F.signum(F.col("Close") - F.col("ref_close"))).cast("double")
            ).alias("d")
        ).first()["d"]
        metrics["directional_accuracy_pct"] = float(direction) * 100.0
        return pred, metrics

    def train(self, spark_df):
        """Train the GBT model and return a dictionary of metrics."""
        print("Training Gradient Boosted Trees model...")
        data = self.create_lagged_features(spark_df)
        train, val, test, cuts = self._split_by_date(data)
        n_train, n_val, n_test = train.count(), val.count(), test.count()
        print(f"Chronological split -> train: {n_train}, validation: {n_val}, test: {n_test} rows")

        assembler = VectorAssembler(
            inputCols=self.feature_columns, outputCol="features", handleInvalid="skip"
        )
        gbt = GBTRegressor(
            featuresCol="features", labelCol="label",
            maxIter=GBT_MAX_ITER, maxDepth=GBT_MAX_DEPTH, stepSize=GBT_LEARNING_RATE,
            subsamplingRate=GBT_SUBSAMPLING_RATE, seed=RANDOM_SEED,
        )
        print(f"Fitting {GBT_MAX_ITER} trees (depth {GBT_MAX_DEPTH}) - this can take a few minutes...")
        self.pipeline_model = Pipeline(stages=[assembler, gbt]).fit(train)
        self.gbt_model = self.pipeline_model.stages[-1]

        _, train_m = self._score(train)
        val_pred, val_m = self._score(val)
        _, test_m = self._score(test)

        # Typical relative error on validation data -> used for the forecast uncertainty band
        resid = val_pred.select(
            F.stddev(F.col("Close") / F.col("price_pred") - 1.0).alias("s")
        ).first()["s"]
        self.residual_std = float(resid) if resid else self.residual_std

        per_ticker = {}
        test_pred, _ = self._score(test)
        rows = test_pred.groupBy("Ticker").agg(
            F.avg(F.abs(F.col("Close") - F.col("price_pred")) / F.col("Close")).alias("mape")
        ).collect()
        for r in rows:
            per_ticker[r["Ticker"]] = float(r["mape"]) * 100.0

        importances = self.gbt_model.featureImportances.toArray()
        top = sorted(zip(self.feature_columns, importances), key=lambda x: -x[1])[:15]

        source = "unknown"
        if os.path.exists(DATA_SOURCE_PATH):
            with open(DATA_SOURCE_PATH) as f:
                source = json.load(f).get("source", "unknown")

        self.metrics = {
            "model": "Spark MLlib GBTRegressor",
            "n_features": len(self.feature_columns),
            "n_trees": GBT_MAX_ITER, "max_depth": GBT_MAX_DEPTH,
            "learning_rate": GBT_LEARNING_RATE, "subsampling_rate": GBT_SUBSAMPLING_RATE,
            "target": "Next-day Close (predicted as a ratio of yesterday's Close)",
            "split": "chronological 80/10/10 by date",
            "split_dates": cuts,
            "rows": {"train": n_train, "val": n_val, "test": n_test},
            "train": train_m, "validation": val_m, "test": test_m,
            "test_mape_by_ticker": per_ticker,
            "residual_std": self.residual_std,
            "top_features": [{"feature": n, "importance": float(v)} for n, v in top],
            "data_source": source,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._print_report()
        return self.metrics

    def _print_report(self):
        m = self.metrics
        print("\n" + "=" * 60)
        print("MODEL PERFORMANCE (dollars)")
        print("=" * 60)
        for part in ("train", "validation", "test"):
            s = m[part]
            print(f"{part:>10}: RMSE ${s['rmse']:.2f} | MAE ${s['mae']:.2f} | "
                  f"R2 {s['r2']:.4f} | mean error {s['mape_pct']:.2f}%")
        b = m["test"]["baseline"]
        print(f"\nNaive baseline on test (tomorrow = today): RMSE ${b['rmse']:.2f} | "
              f"mean error {b['mape_pct']:.2f}%")
        print(f"Directional accuracy on test: {m['test']['directional_accuracy_pct']:.1f}%")
        verdict = "BEATS" if m["test"]["rmse"] < b["rmse"] else "does NOT beat"
        print(f"-> The GBT {verdict} the naive baseline on RMSE.")
        print("=" * 60)

    # ------------------------------------------------------------- prediction
    @staticmethod
    def _to_history_frame(df, ticker):
        """Accept a Spark or pandas DataFrame (any column-name case) -> clean pandas frame."""
        if hasattr(df, "collect"):                      # a Spark DataFrame
            df = spark_to_pandas(df.filter(F.upper(F.col("Ticker")) == ticker.upper()))
        else:
            df = df.copy()
        rename = {c: c.capitalize() for c in df.columns if c.lower() in
                  ("ticker", "date", "open", "high", "low", "close", "volume")}
        df = df.rename(columns=rename)
        if "Ticker" in df.columns:
            df = df[df["Ticker"].str.upper() == ticker.upper()]
        df["Date"] = pd.to_datetime(df["Date"])
        return df.sort_values("Date").reset_index(drop=True)

    def predict_future(self, df, ticker, num_days=7, add_variation=False):
        """
        Forecast the next `num_days` closing prices for one ticker.

        df: history for the ticker (Spark or pandas, at least 30 rows).
        Returns a pandas DataFrame: Date, Predicted_Close, Change_Pct, Lower, Upper.

        add_variation=True adds ~1% random noise (like the original assignment hint).
        It is OFF by default because noise is not real model output.
        """
        if self.gbt_model is None:
            raise RuntimeError("Model is not trained or loaded. Run training first.")
        num_days = int(num_days)
        if not 1 <= num_days <= 30:
            raise ValueError("num_days must be between 1 and 30.")

        history = self._to_history_frame(df, ticker)
        if len(history) < self.lookback_days:
            raise ValueError(f"{ticker}: need {self.lookback_days}+ days of data, found {len(history)}.")

        gbt = self.gbt_model
        rng = np.random.default_rng(RANDOM_SEED)
        last_actual = float(history["Close"].iloc[-1])
        next_dates = pd.bdate_range(history["Date"].iloc[-1] + pd.Timedelta(days=1), periods=num_days)

        rows = []
        for step, date in enumerate(next_dates, start=1):
            features, ref_close = build_feature_vector(history, self.lookback_days)
            ratio = float(gbt.predict(Vectors.dense(features)))
            price = ratio * ref_close
            if add_variation:
                price *= 1.0 + rng.normal(0, 0.01)
            band = price * self.residual_std * np.sqrt(step)
            rows.append({
                "Date": date, "Predicted_Close": round(price, 2),
                "Change_Pct": round((price / last_actual - 1) * 100, 2),
                "Lower": round(price - band, 2), "Upper": round(price + band, 2),
            })
            # Add the predicted day to the history so the next step can use it.
            history = pd.concat([history, pd.DataFrame([{
                "Date": date, "Open": price, "High": price, "Low": price, "Close": price,
                "Volume": float(history["Volume"].iloc[-self.lookback_days:].mean()),
            }])], ignore_index=True)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ save / load
    # Spark's built-in model.save() writes through Hadoop, which needs the native
    # "winutils" files on Windows. Instead we store the trained GBT with plain Java
    # serialization (one file) - no Hadoop involved, works on every operating system.
    def save_model(self, filepath=None):
        if self.gbt_model is None:
            raise RuntimeError("Nothing to save: train the model first.")
        filepath = filepath or FORECASTER_MODEL_PATH
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        jvm = self.spark._jvm
        stream = jvm.java.io.ObjectOutputStream(jvm.java.io.FileOutputStream(filepath))
        try:
            stream.writeObject(self.gbt_model._java_obj)
        finally:
            stream.close()
        self.metrics["feature_columns"] = self.feature_columns
        metrics_path = FORECASTER_METRICS_PATH
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"Model saved: {filepath}")

    def load_model(self, filepath=None):
        filepath = filepath or FORECASTER_MODEL_PATH
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"No trained model at {filepath}. Train the model first "
                                    "(python main.py, option 4).")
        jvm = self.spark._jvm
        stream = jvm.java.io.ObjectInputStream(jvm.java.io.FileInputStream(filepath))
        try:
            java_model = stream.readObject()
        finally:
            stream.close()
        self.gbt_model = GBTRegressionModel(java_model)
        self.pipeline_model = None
        self.metrics = load_forecaster_metrics()
        self.feature_columns = list(self.metrics.get("feature_columns") or self.feature_columns)
        if int(self.gbt_model.numFeatures) != len(self.feature_columns):
            raise ValueError("The saved model does not match the feature list. Retrain the model.")
        self.lookback_days = len(self.feature_columns) // len(LAG_BASE_COLUMNS)
        self.residual_std = self.metrics.get("residual_std", self.residual_std)
        print(f"Model loaded: {filepath}")


def load_forecaster_metrics():
    """Read the saved metrics JSON (empty dict if the model was never trained)."""
    if os.path.exists(FORECASTER_METRICS_PATH):
        with open(FORECASTER_METRICS_PATH) as f:
            return json.load(f)
    return {}


def run_model_training(spark=None):
    """Load processed data -> train -> save."""
    print("=" * 60)
    print("SPARK GBT FORECASTER TRAINING")
    print("=" * 60)
    spark = spark or get_spark("GBTTraining")
    if not os.path.isfile(PROCESSED_PARQUET_PATH):
        raise FileNotFoundError(
            "Processed data file not found (data/processed_stocks.parquet). "
            "Run preprocessing first (menu option 2).")
    import pandas as pd

    pdf = pd.read_parquet(PROCESSED_PARQUET_PATH)
    columns = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
    data = pandas_to_spark(spark, pdf[columns])
    forecaster = SparkGBTForecaster(spark)
    forecaster.train(data)
    forecaster.save_model()

    # Quick demo forecast
    ticker = str(pdf["Ticker"].iloc[0])
    print(f"\nDemo: next {FORECAST_DAYS} days for {ticker}")
    print(forecaster.predict_future(pdf[pdf["Ticker"] == ticker], ticker, FORECAST_DAYS).to_string(index=False))
    return forecaster


if __name__ == "__main__":
    session = get_spark("GBTTraining")
    run_model_training(session)
    session.stop()
