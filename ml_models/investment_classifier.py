"""
Investment Classifier - labels each stock High / Medium / Low

HOW IT WORKS
------------
1. For a stock, look at the trailing 90 days and compute 17 features
   (returns, RSI, volatility, Sharpe ratio, moving-average trends, ...).
2. A transparent, rule-based COMPOSITE SCORE (0-10) is computed:
       Score = 0.30*Return + 0.20*Trend + 0.15*RSI + 0.15*Volatility + 0.20*Sharpe
   (each part is first turned into a 0-10 sub-score)
       High   : score >= 7
       Medium : 4 <= score < 7
       Low    : score < 4
3. A Random Forest is trained on many historical snapshots (one every 5 trading
   days, for every stock) to predict that label from the 17 features.

HONEST NOTE: the labels come from the formula, so the Random Forest learns to
reproduce the formula. The score is the real decision logic; the forest adds
class probabilities and feature importances. Nothing here is financial advice.

Run:  python ml_models/investment_classifier.py
"""

import json
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (  # noqa: E402
    CLASSIFIER_METRICS_PATH, CLASSIFIER_MODEL_PATH, CLASSIFIER_STEP, CLASSIFIER_WINDOW,
    HIGH_SCORE_THRESHOLD, MEDIUM_SCORE_THRESHOLD, RANDOM_SEED, RF_N_ESTIMATORS, get_logger,
)

logger = get_logger("classifier")

FEATURE_NAMES = [
    "total_return", "return_7d", "return_30d", "avg_rsi", "current_rsi",
    "volatility_pct", "sharpe_ratio", "ma7_vs_ma30", "ma30_vs_ma90",
    "price_vs_ma30", "price_vs_ma90", "max_drawdown", "pct_up_days",
    "avg_daily_return", "volatility_trend", "volume_trend", "distance_from_high",
]

FEATURE_DESCRIPTIONS = {
    "total_return": "Price change from the first to the last day of the window",
    "return_7d": "Price change over the last 7 trading days",
    "return_30d": "Price change over the last 30 trading days",
    "avg_rsi": "Average RSI over the window (momentum)",
    "current_rsi": "Most recent RSI (>70 overbought, <30 oversold)",
    "volatility_pct": "Standard deviation of daily returns (risk)",
    "sharpe_ratio": "Average daily return divided by its standard deviation",
    "ma7_vs_ma30": "Short-term trend: 7-day average vs 30-day average",
    "ma30_vs_ma90": "Medium-term trend: 30-day average vs 90-day average",
    "price_vs_ma30": "How far the price is above/below its 30-day average",
    "price_vs_ma90": "How far the price is above/below its 90-day average",
    "max_drawdown": "Largest peak-to-trough fall inside the window",
    "pct_up_days": "Share of days with a positive return",
    "avg_daily_return": "Average daily return",
    "volatility_trend": "Recent volatility vs earlier volatility (rising = riskier)",
    "volume_trend": "Recent 7-day volume vs 30-day volume (interest)",
    "distance_from_high": "How far the price is below the highest price in the window",
}


def _clip(x, low=0.0, high=10.0):
    return float(np.clip(x, low, high))


def compute_features(window_df):
    """
    Compute the 17 features from a trailing window of processed data
    (pandas, oldest row first, columns: close, volume, ma_7, ma_30, ma_90, rsi, daily_return).
    """
    w = window_df
    close = w["close"].to_numpy(dtype=float)
    returns = w["daily_return"].to_numpy(dtype=float)
    last = close[-1]
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    mean = returns.mean()
    running_max = np.maximum.accumulate(close)
    half = max(len(returns) // 2, 2)
    early_vol = returns[:half].std(ddof=1)
    late_vol = returns[-half:].std(ddof=1)

    def pct(n):
        n = min(n, len(close) - 1)
        return close[-1] / close[-1 - n] - 1.0

    row = w.iloc[-1]
    vol = w["volume"].to_numpy(dtype=float)
    return {
        "total_return": close[-1] / close[0] - 1.0,
        "return_7d": pct(7),
        "return_30d": pct(30),
        "avg_rsi": float(w["rsi"].mean()),
        "current_rsi": float(row["rsi"]),
        "volatility_pct": float(std),
        "sharpe_ratio": float(mean / std) if std > 0 else 0.0,
        "ma7_vs_ma30": float(row["ma_7"] / row["ma_30"] - 1.0),
        "ma30_vs_ma90": float(row["ma_30"] / row["ma_90"] - 1.0),
        "price_vs_ma30": float(last / row["ma_30"] - 1.0),
        "price_vs_ma90": float(last / row["ma_90"] - 1.0),
        "max_drawdown": float((close / running_max - 1.0).min()),
        "pct_up_days": float((returns > 0).mean()),
        "avg_daily_return": float(mean),
        "volatility_trend": float(late_vol / early_vol) if early_vol > 0 else 1.0,
        "volume_trend": float(vol[-7:].mean() / vol[-30:].mean()) if vol[-30:].mean() > 0 else 1.0,
        "distance_from_high": float(last / close.max() - 1.0),
    }


def composite_score(f):
    """Turn the features into a 0-10 score. Returns (score, dict of the 5 sub-scores)."""
    parts = {
        "Return": _clip(5 + f["total_return"] * 25),                              # +20% -> 10
        "Trend": _clip(5 + 50 * f["ma7_vs_ma30"] + 50 * f["ma30_vs_ma90"]),
        "RSI": _clip(10 - abs(f["current_rsi"] - 55) / 4.5),                       # best near 55
        "Volatility": _clip(10 - (f["volatility_pct"] - 0.01) / 0.03 * 10),       # calm = high
        "Sharpe": _clip(5 + f["sharpe_ratio"] * 25),
    }
    weights = {"Return": 0.30, "Trend": 0.20, "RSI": 0.15, "Volatility": 0.15, "Sharpe": 0.20}
    score = sum(parts[k] * weights[k] for k in parts)
    return float(score), parts


def score_to_label(score):
    if score >= HIGH_SCORE_THRESHOLD:
        return "High"
    if score >= MEDIUM_SCORE_THRESHOLD:
        return "Medium"
    return "Low"


def explain(ticker, label, score, parts, f):
    """A plain-English explanation of a classification."""
    best = max(parts, key=parts.get)
    worst = min(parts, key=parts.get)
    return (
        f"{ticker} scores {score:.1f}/10 -> {label} potential. "
        f"Strongest factor: {best} ({parts[best]:.1f}/10). "
        f"Weakest factor: {worst} ({parts[worst]:.1f}/10). "
        f"90-day return {f['total_return']:+.1%}, RSI {f['current_rsi']:.0f}, "
        f"daily volatility {f['volatility_pct']:.1%}."
    )


class InvestmentClassifier:
    """Random Forest classifier on top of the composite score."""

    def __init__(self, window=CLASSIFIER_WINDOW, step=CLASSIFIER_STEP):
        self.window = window
        self.step = step
        self.model = None
        self.metrics = {}

    def engineer_features(self, df):
        """
        Build training snapshots from the processed data (pandas, lower-case columns).
        Returns a DataFrame: ticker, date, the 17 features, score, label.
        """
        records = []
        for ticker, g in df.groupby("ticker"):
            g = g.sort_values("date").reset_index(drop=True)
            for end in range(self.window, len(g) + 1, self.step):
                snapshot = g.iloc[end - self.window:end]
                f = compute_features(snapshot)
                score, _ = composite_score(f)
                records.append({"ticker": ticker, "date": snapshot["date"].iloc[-1], **f,
                                "score": score, "label": score_to_label(score)})
        return pd.DataFrame(records)

    def train(self, df):
        """Train on the older 80% of dates, test on the newest 20% (chronological)."""
        snapshots = self.engineer_features(df)
        if len(snapshots) < 20:
            raise ValueError("Not enough history to train the classifier.")
        dates = np.sort(snapshots["date"].unique())
        cut = dates[int(len(dates) * 0.8)]
        train = snapshots[snapshots["date"] < cut]
        test = snapshots[snapshots["date"] >= cut]

        self.model = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_SEED, class_weight="balanced"
        )
        self.model.fit(train[FEATURE_NAMES], train["label"])
        pred = self.model.predict(test[FEATURE_NAMES])
        precision, recall, f1, _ = precision_recall_fscore_support(
            test["label"], pred, average="weighted", zero_division=0
        )
        importances = sorted(zip(FEATURE_NAMES, self.model.feature_importances_), key=lambda x: -x[1])
        self.metrics = {
            "model": "RandomForestClassifier", "n_features": len(FEATURE_NAMES),
            "n_estimators": RF_N_ESTIMATORS,
            "samples": {"train": int(len(train)), "test": int(len(test))},
            "label_distribution": snapshots["label"].value_counts().to_dict(),
            "accuracy": float(accuracy_score(test["label"], pred)),
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "feature_importances": [{"feature": n, "importance": float(v)} for n, v in importances],
            "note": "Labels come from the composite score formula; the forest learns to reproduce it.",
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        }
        print("\nClassifier results (test set = newest 20% of dates)")
        print(f"  Accuracy {self.metrics['accuracy']:.3f} | Precision {precision:.3f} | "
              f"Recall {recall:.3f} | F1 {f1:.3f}")
        print(f"  Label distribution: {self.metrics['label_distribution']}")
        return self.metrics

    def classify_latest(self, df):
        """Classify every ticker using its latest 90 days. Returns a list of dicts."""
        results = []
        for ticker, g in df.groupby("ticker"):
            g = g.sort_values("date")
            if len(g) < self.window:
                continue
            f = compute_features(g.iloc[-self.window:])
            score, parts = composite_score(f)
            label = score_to_label(score)
            result = {"ticker": ticker, "score": round(score, 2), "label": label,
                      "sub_scores": {k: round(v, 1) for k, v in parts.items()},
                      "features": f, "explanation": explain(ticker, label, score, parts, f)}
            if self.model is not None:
                proba = self.model.predict_proba(pd.DataFrame([f])[FEATURE_NAMES])[0]
                result["model_label"] = str(self.model.predict(pd.DataFrame([f])[FEATURE_NAMES])[0])
                result["model_probabilities"] = {c: round(float(p), 3)
                                                 for c, p in zip(self.model.classes_, proba)}
            results.append(result)
        return sorted(results, key=lambda r: -r["score"])

    def save(self):
        os.makedirs(os.path.dirname(CLASSIFIER_MODEL_PATH), exist_ok=True)
        joblib.dump(self.model, CLASSIFIER_MODEL_PATH)
        with open(CLASSIFIER_METRICS_PATH, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"Classifier saved: {CLASSIFIER_MODEL_PATH}")

    def load(self):
        if not os.path.exists(CLASSIFIER_MODEL_PATH):
            raise FileNotFoundError("Classifier not trained yet. Run model training first.")
        self.model = joblib.load(CLASSIFIER_MODEL_PATH)
        self.metrics = load_classifier_metrics()


def load_classifier_metrics():
    if os.path.exists(CLASSIFIER_METRICS_PATH):
        with open(CLASSIFIER_METRICS_PATH) as f:
            return json.load(f)
    return {}


def run_classifier_training():
    """Train the classifier from the SQLite database and print the latest classifications."""
    from sql_interface.database_manager import DatabaseManager

    print("=" * 60)
    print("INVESTMENT CLASSIFIER TRAINING")
    print("=" * 60)
    db = DatabaseManager()
    frames = [db.get_stock_data(t) for t in db.get_tickers()]
    data = pd.concat(frames, ignore_index=True)
    clf = InvestmentClassifier()
    clf.train(data)
    clf.save()
    print("\nLatest classification:")
    for r in clf.classify_latest(data):
        print(f"  {r['ticker']}: {r['label']} (Score: {r['score']})")
    return clf


if __name__ == "__main__":
    run_classifier_training()
