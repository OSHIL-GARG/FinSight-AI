"""
Unit and integration tests.   Run:  pytest tests/test_pipeline.py -v

Tests that need Spark are skipped automatically if Java is not installed.
No internet is needed: all tests use generated sample data.
"""

import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chatbot.intent_detector import detect_intent, extract_days  # noqa: E402
from data_collection.sample_data import generate_ticker  # noqa: E402
from data_collection.stock_downloader import validate_frames  # noqa: E402
from ml_models.investment_classifier import (  # noqa: E402
    FEATURE_NAMES, InvestmentClassifier, composite_score, score_to_label,
)
from ml_models.spark_gbt_forecaster import build_feature_vector, feature_column_names  # noqa: E402
from sql_interface.database_manager import DatabaseManager  # noqa: E402
from utils.spark_session import pandas_to_spark, spark_to_pandas  # noqa: E402

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="Java is not installed")


# ------------------------------------------------------------------ data collection
def test_valid_data_passes_validation():
    assert validate_frames({"AAPL": generate_ticker("AAPL", 300)}) == []


def test_validation_catches_problems():
    df = generate_ticker("AAPL", 300)
    short = validate_frames({"AAPL": df.head(50)})
    assert any("rows" in p for p in short)
    bad = df.copy()
    bad.loc[10, "Close"] = -5
    assert any("non-positive" in p for p in validate_frames({"AAPL": bad}))
    dup = pd.concat([df, df.iloc[[0]]])
    assert any("duplicate" in p for p in validate_frames({"AAPL": dup}))
    spike = df.copy()
    spike.loc[20, "Close"] = spike.loc[19, "Close"] * 3
    assert any("extreme" in p for p in validate_frames({"AAPL": spike}))
    assert validate_frames({}) != []


# ---------------------------------------------------------------------- chatbot intents
@pytest.mark.parametrize("text,intent,ticker,days", [
    ("Predict AAPL next 7 days", "PREDICT", "AAPL", 7),
    ("Show TSLA forecast for 5 days", "PREDICT", "TSLA", 5),
    ("MSFT prediction next 10 days", "PREDICT", "MSFT", 10),
    ("Show GOOGL latest data", "DATA", "GOOGL", None),
    ("Get AMZN data", "DATA", "AMZN", None),
    ("Tell me about TSLA", "DATA", "TSLA", None),
    ("Is MSFT a good investment?", "CLASSIFY", "MSFT", None),
    ("forecast apple for 2 weeks", "PREDICT", "AAPL", 14),
])
def test_intent_with_ticker(text, intent, ticker, days):
    result = detect_intent(text)
    assert result.name == intent and result.tickers[0] == ticker and result.days == days


@pytest.mark.parametrize("text,intent", [
    ("What is RSI?", "GENERAL"), ("Explain moving averages", "GENERAL"),
    ("hi", "GREETING"), ("help", "HELP"), ("tell me a joke", "OFF_TOPIC"),
    ("Rate all stocks", "CLASSIFY"),
    ("Explain what stock market forecasting means in simple English.", "GENERAL"),
    ("How does price prediction work?", "GENERAL"),
    ("What is a good investment strategy?", "GENERAL"),
])
def test_intent_without_ticker(text, intent):
    assert detect_intent(text, last_ticker="AAPL").name == intent


def test_followup_uses_context_and_limits():
    result = detect_intent("what about 10 days?", last_ticker="TSLA")
    assert (result.name, result.tickers, result.days, result.used_context) == ("PREDICT", ["TSLA"], 10, True)
    assert detect_intent("predict AAPL next 500 days").days == 30   # capped
    assert detect_intent("predict NVDA next 5 days").unsupported == ["NVDA"]
    assert detect_intent("compare AAPL and MSFT").name == "COMPARE"
    assert extract_days("next week") == 7


# ---------------------------------------------------------------------------- database
@pytest.fixture()
def processed_frame():
    frames = []
    for t in ("AAA", "BBB"):
        d = generate_ticker("AAPL", 150).drop(columns="Ticker")
        d["Ticker"] = t
        d["MA_7"] = d["MA_30"] = d["MA_90"] = d["Close"]
        d["RSI"], d["Volatility"], d["Daily_Return"], d["Sharpe_Ratio"] = 55.0, 1.0, 0.001, 0.1
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def test_database_roundtrip(tmp_path, processed_frame):
    db = DatabaseManager(str(tmp_path / "t.db"))
    assert not db.exists()
    assert db.load_dataframe(processed_frame) == 300
    assert db.get_tickers() == ["AAA", "BBB"]
    assert len(db.get_stock_data("aaa")) == 150                # case-insensitive
    recent = db.get_stock_data("AAA", days=5)
    assert len(recent) == 5 and recent["date"].is_monotonic_increasing
    assert len(db.get_latest_prices()) == 2
    assert db.get_stock_data("NOPE").empty
    # Reloading replaces data instead of duplicating it
    db.load_dataframe(processed_frame)
    assert db.count_rows() == 300


def test_database_sql_injection_is_harmless(tmp_path, processed_frame):
    db = DatabaseManager(str(tmp_path / "t.db"))
    db.load_dataframe(processed_frame)
    assert db.get_stock_data("AAA'; DROP TABLE stock_data;--").empty
    assert db.count_rows() == 300


# -------------------------------------------------------------------------- classifier
def _classifier_frame():
    rows = []
    for t, drift in (("UP", 0.002), ("DOWN", -0.002), ("FLAT", 0.0)):
        rng = np.random.default_rng(1)
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, 400)))
        s = pd.Series(close)
        rows.append(pd.DataFrame({
            "ticker": t, "date": pd.bdate_range("2023-01-02", periods=400), "close": close,
            "volume": 1e6, "ma_7": s.rolling(7, min_periods=1).mean(),
            "ma_30": s.rolling(30, min_periods=1).mean(), "ma_90": s.rolling(90, min_periods=1).mean(),
            "rsi": 55.0, "daily_return": s.pct_change().fillna(0)}))
    return pd.concat(rows, ignore_index=True)


def test_score_and_labels():
    assert score_to_label(7.0) == "High" and score_to_label(4.0) == "Medium"
    assert score_to_label(3.99) == "Low" and score_to_label(9) == "High"
    good = dict(total_return=0.3, ma7_vs_ma30=0.05, ma30_vs_ma90=0.05, current_rsi=55,
                volatility_pct=0.01, sharpe_ratio=0.3)
    bad = dict(total_return=-0.3, ma7_vs_ma30=-0.05, ma30_vs_ma90=-0.05, current_rsi=95,
               volatility_pct=0.05, sharpe_ratio=-0.3)
    assert composite_score(good)[0] > 9 and composite_score(bad)[0] < 1


def test_classifier_trains_and_ranks():
    assert len(FEATURE_NAMES) == 17
    clf = InvestmentClassifier()
    metrics = clf.train(_classifier_frame())
    assert 0 <= metrics["accuracy"] <= 1
    ranked = clf.classify_latest(_classifier_frame())
    assert [r["ticker"] for r in ranked][0] == "UP" and ranked[-1]["ticker"] == "DOWN"
    assert ranked[0]["label"] == "High" and ranked[-1]["label"] == "Low"


# ---------------------------------------------------------------------------- features
def test_feature_vector_shape_and_scaling():
    assert len(feature_column_names()) == 150
    hist = generate_ticker("MSFT", 60)
    vec, ref = build_feature_vector(hist)
    assert len(vec) == 150 and ref == hist["Close"].iloc[-1]
    assert vec[0] == pytest.approx(1.0)                         # Close_lag_1 / ref_close
    with pytest.raises(ValueError):
        build_feature_vector(hist.head(10))


# ------------------------------------------------------------- Spark (integration)
@pytest.fixture(scope="module")
def spark():
    from utils.spark_session import get_spark
    session = get_spark("tests", driver_memory="2g")
    yield session
    session.stop()


@pytest.fixture()
def windows_like(monkeypatch):
    """
    Simulate native Windows (no winutils): Spark's Hadoop-based Parquet/model writers and
    readers are BLOCKED. If any project code still used them, the test would fail here.
    """
    def blocked(*args, **kwargs):
        raise AssertionError("Hadoop file layer used - this breaks on Windows without winutils")

    import pyspark.ml.util as ml_util
    import pyspark.sql.readwriter as rw
    for owner, names in ((rw.DataFrameWriter, ("parquet", "save")),
                         (rw.DataFrameReader, ("parquet",)),
                         (ml_util.MLWriter, ("save",)), (ml_util.JavaMLWriter, ("save",)),
                         (ml_util.MLReader, ("load",)), (ml_util.JavaMLReader, ("load",))):
        for name in names:
            monkeypatch.setattr(owner, name, blocked, raising=False)


def test_pandas_spark_roundtrip(spark):
    frame = generate_ticker("AAPL", 20)
    back = spark_to_pandas(pandas_to_spark(spark, frame)).sort_values("Date").reset_index(drop=True)
    assert len(back) == 20 and back["Ticker"].iloc[0] == "AAPL"
    assert np.allclose(back["Close"].to_numpy(), frame["Close"].to_numpy())
    assert list(pd.to_datetime(back["Date"]).dt.date) == list(pd.to_datetime(frame["Date"]).dt.date)


@needs_java
def test_spark_indicators_match_pandas(spark, tmp_path, windows_like):
    from preprocessing.spark_preprocessor import SparkPreprocessor
    raw = generate_ticker("AAPL", 200)
    raw.to_csv(tmp_path / "AAPL_stock_data.csv", index=False)
    pre = SparkPreprocessor(spark)
    processed = pre.process(pre.load_csv_files(str(tmp_path)))
    out = spark_to_pandas(processed).sort_values("Date")
    assert list(out.columns)[:7] == ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
    assert len(out) == 199 and out.isna().sum().sum() == 0
    close = raw["Close"].reset_index(drop=True)
    expected_ma = close.rolling(30, min_periods=1).mean().iloc[1:].to_numpy()
    assert np.allclose(out["MA_30"].to_numpy(), expected_ma)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    assert np.allclose(out["RSI"].to_numpy()[20:], rsi.iloc[1:].to_numpy()[20:], atol=1e-6)
    assert out["RSI"].between(0, 100).all()

    # Saving works without Hadoop, and replaces a stale EMPTY folder from an earlier failed run
    target = tmp_path / "processed_stocks.parquet"
    target.mkdir()
    pre.save_to_parquet(processed, str(target))
    assert target.is_file() and len(pd.read_parquet(target)) == 199

    db = DatabaseManager(str(tmp_path / "t.db"))
    assert db.load_from_parquet(str(target)) == 199
    empty = tmp_path / "empty.parquet"
    empty.mkdir()
    with pytest.raises(ValueError, match="empty"):
        db.load_from_parquet(str(empty))


@needs_java
def test_forecaster_end_to_end(spark, tmp_path, monkeypatch, windows_like):
    """Train a tiny model, check Spark features == pandas features, save, reload, forecast."""
    import ml_models.spark_gbt_forecaster as fc
    monkeypatch.setattr(fc, "GBT_MAX_ITER", 5)
    monkeypatch.setattr(fc, "FORECASTER_METRICS_PATH", str(tmp_path / "m.json"))
    model_file = str(tmp_path / "forecaster.model")
    frames = pd.concat([generate_ticker(t, 220) for t in ("AAPL", "TSLA")], ignore_index=True)
    sdf = pandas_to_spark(spark, frames)
    forecaster = fc.SparkGBTForecaster(spark)

    feats = spark_to_pandas(forecaster.create_lagged_features(sdf).filter("Ticker = 'AAPL'"))
    row = feats.sort_values("Date").iloc[-1]
    hist = frames[frames.Ticker == "AAPL"].sort_values("Date")
    hist = hist[hist["Date"] < pd.Timestamp(row["Date"])]       # lags use days BEFORE the row
    vec, ref = fc.build_feature_vector(hist)
    assert np.allclose(vec, row[forecaster.feature_columns].to_numpy(dtype=float))
    assert ref == pytest.approx(row["ref_close"])

    metrics = forecaster.train(sdf)
    assert metrics["rows"]["train"] > metrics["rows"]["test"] > 0
    before = forecaster.predict_future(frames, "AAPL", 5)
    forecaster.save_model(model_file)
    assert os.path.isfile(model_file)

    loaded = fc.SparkGBTForecaster(spark)
    loaded.load_model(model_file)
    out = loaded.predict_future(frames, "AAPL", 5)
    assert np.allclose(out["Predicted_Close"], before["Predicted_Close"])   # identical after reload
    assert len(out) == 5 and (out["Predicted_Close"] > 0).all()
    assert (out["Lower"] <= out["Predicted_Close"]).all() and (out["Upper"] >= out["Predicted_Close"]).all()
    assert out["Date"].is_monotonic_increasing
    with pytest.raises(ValueError):
        loaded.predict_future(frames, "AAPL", 99)
    with pytest.raises(FileNotFoundError):
        fc.SparkGBTForecaster(spark).load_model(str(tmp_path / "missing.model"))
