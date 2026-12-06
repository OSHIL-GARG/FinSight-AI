"""
Streamlit Dashboard - five tabs

  1. Stock Data Viewer       2. Technical Indicators    3. ML Predictions
  4. Investment Classification    5. Model Explanations

Run:  streamlit run dashboard/dashboard_app.py --server.port 8501
Then open http://localhost:8501
"""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (  # noqa: E402
    COMPANY_NAMES, DISCLAIMER, GBT_LEARNING_RATE, GBT_MAX_DEPTH, GBT_MAX_ITER,
    GBT_SUBSAMPLING_RATE, LAG_BASE_COLUMNS, LOOKBACK_DAYS,
)
from ml_models.investment_classifier import (  # noqa: E402
    FEATURE_DESCRIPTIONS, FEATURE_NAMES, InvestmentClassifier, load_classifier_metrics,
)
from ml_models.spark_gbt_forecaster import (  # noqa: E402
    SparkGBTForecaster, feature_column_names, load_forecaster_metrics,
)
from sql_interface.database_manager import DatabaseManager  # noqa: E402
from utils.spark_session import get_spark  # noqa: E402

st.set_page_config(page_title="Financial Analysis Dashboard", page_icon="📊", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 85% -10%, #12324a 0%, #0B1424 55%); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 3.2rem; }
h1, h2, h3 { font-family: 'Sora', sans-serif !important; }
[data-testid="stMetric"] { background:#12233C; border:1px solid #1F3350; border-radius:14px; padding:.7rem 1rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

TEAL, AMBER, PURPLE, PINK = "#2DD4BF", "#F59E0B", "#A78BFA", "#F472B6"
LAYOUT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
              margin=dict(l=10, r=10, t=60, b=10),
              legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))


# ----------------------------------------------------------------------------
# Cached data / models
# ----------------------------------------------------------------------------
@st.cache_resource
def get_db():
    return DatabaseManager()


@st.cache_data(ttl=300)
def load_ticker(ticker):
    return get_db().get_stock_data(ticker)


@st.cache_data(ttl=300)
def load_all():
    db = get_db()
    return pd.concat([db.get_stock_data(t) for t in db.get_tickers()], ignore_index=True)


@st.cache_resource(show_spinner="Starting the Spark ML engine (first forecast takes ~20 seconds)...")
def load_forecaster():
    forecaster = SparkGBTForecaster(get_spark("Dashboard", driver_memory="2g"))
    forecaster.load_model()
    return forecaster


@st.cache_resource
def load_classifier():
    clf = InvestmentClassifier()
    try:
        clf.load()
    except FileNotFoundError:
        pass
    return clf


if not get_db().exists():
    st.error("No data found. Run the pipeline first: `python main.py` (options 1-4).")
    st.stop()

tickers = get_db().get_tickers()
st.title("📊 Financial Analysis Dashboard")
st.caption("PySpark features · Spark MLlib GBT forecasts · Random Forest ratings")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Stock Data", "🧮 Technical Indicators", "🔮 ML Predictions",
    "🏅 Investment Classification", "🧠 Model Explanations"])

# ----------------------------------------------------------------------------
# Tab 1: Stock Data Viewer
# ----------------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns([1, 2])
    ticker = c1.selectbox("Stock", tickers, format_func=lambda t: f"{t} - {COMPANY_NAMES.get(t, t)}",
                          key="t1")
    df = load_ticker(ticker)
    min_d, max_d = df["date"].min().date(), df["date"].max().date()
    start, end = c2.slider("Date range", min_d, max_d, (min_d, max_d), key="r1")
    view = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)]

    last, prev = df.iloc[-1], df.iloc[-2]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest close", f"${last['close']:,.2f}", f"{last['close'] / prev['close'] - 1:+.2%}")
    m2.metric("Period high", f"${view['high'].max():,.2f}")
    m3.metric("Period low", f"${view['low'].min():,.2f}")
    m4.metric("Avg. volume", f"{view['volume'].mean() / 1e6:,.1f}M")

    fig = go.Figure(go.Scatter(x=view["date"], y=view["close"], line=dict(color=TEAL, width=2),
                               fill="tozeroy", fillcolor="rgba(45,212,191,0.08)", name="Close"))
    fig.update_layout(title=f"{ticker} closing price", yaxis_title="USD", **LAYOUT)
    st.plotly_chart(fig)

    st.subheader("Historical data")
    shown = view.sort_values("date", ascending=False).copy()
    shown["date"] = shown["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(shown.round(2), hide_index=True)
    st.download_button("⬇️ Download CSV", shown.to_csv(index=False), f"{ticker}_data.csv", "text/csv")

# ----------------------------------------------------------------------------
# Tab 2: Technical Indicators
# ----------------------------------------------------------------------------
with tab2:
    c1, c2 = st.columns([1, 2])
    ticker2 = c1.selectbox("Stock", tickers, key="t2")
    days = c2.slider("Days to show", 30, 730, 252, key="d2")
    d = load_ticker(ticker2).tail(days)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["date"], y=d["close"], name="Close", line=dict(color=TEAL, width=2)))
    for col, color in (("ma_7", AMBER), ("ma_30", PURPLE), ("ma_90", PINK)):
        fig.add_trace(go.Scatter(x=d["date"], y=d[col], name=col.upper().replace("_", " "),
                                 line=dict(color=color, width=1.3)))
    fig.update_layout(title="Price and moving averages", yaxis_title="USD", **LAYOUT)
    st.plotly_chart(fig)

    fig = go.Figure(go.Scatter(x=d["date"], y=d["rsi"], line=dict(color=AMBER, width=1.8), name="RSI"))
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.12, line_width=0,
                  annotation_text="Overbought", annotation_position="top left")
    fig.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.12, line_width=0,
                  annotation_text="Oversold", annotation_position="bottom left")
    fig.update_layout(title="RSI (14 days)", yaxis=dict(range=[0, 100]), **LAYOUT)
    st.plotly_chart(fig)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("30-day volatility (std. dev. of price)",
                                                        "Rolling Sharpe ratio (30 days)"))
    fig.add_trace(go.Scatter(x=d["date"], y=d["volatility"], line=dict(color=PURPLE), name="Volatility"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=d["date"], y=d["sharpe_ratio"], line=dict(color=TEAL), name="Sharpe"),
                  row=1, col=2)
    fig.update_layout(showlegend=False, **{k: v for k, v in LAYOUT.items() if k != "legend"})
    st.plotly_chart(fig)

# ----------------------------------------------------------------------------
# Tab 3: ML Predictions
# ----------------------------------------------------------------------------
with tab3:
    st.markdown("Forecasts use the trained **Spark MLlib GBT** model. Each day is predicted from the "
                "previous 30 days, then fed back in to predict the next day.")
    c1, c2, c3 = st.columns([1, 2, 1])
    ticker3 = c1.selectbox("Stock", tickers, key="t3")
    n_days = c2.slider("Days to predict", 1, 30, 7, key="n3")
    run = c3.button("Run forecast", type="primary", key="run3")
    if run:
        try:
            hist = load_ticker(ticker3)
            st.session_state["forecast"] = (ticker3, hist, load_forecaster().predict_future(hist, ticker3, n_days))
        except FileNotFoundError:
            st.error("The forecasting model has not been trained yet. Run `python main.py`, option 4.")
        except Exception as error:
            st.error(f"Could not create the forecast: {error}")
    if "forecast" in st.session_state:
        tk, hist, fc = st.session_state["forecast"]
        h = hist.tail(60)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h["date"], y=h["close"], name="Actual", line=dict(color=TEAL, width=2)))
        fig.add_trace(go.Scatter(x=list(fc["Date"]) + list(fc["Date"])[::-1],
                                 y=list(fc["Upper"]) + list(fc["Lower"])[::-1], fill="toself",
                                 fillcolor="rgba(245,158,11,0.15)", line=dict(width=0),
                                 name="Typical error range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[h["date"].iloc[-1]] + list(fc["Date"]),
                                 y=[h["close"].iloc[-1]] + list(fc["Predicted_Close"]), name="Forecast",
                                 line=dict(color=AMBER, width=2, dash="dash"), mode="lines+markers"))
        fig.update_layout(title=f"{tk}: {len(fc)}-day forecast", yaxis_title="USD", **LAYOUT)
        st.plotly_chart(fig)
        out = fc.copy()
        out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(out.rename(columns={"Predicted_Close": "Predicted Close ($)",
                                         "Change_Pct": "Change vs last close (%)",
                                         "Lower": "Lower ($)", "Upper": "Upper ($)"}), hide_index=True)
        st.caption(DISCLAIMER)

# ----------------------------------------------------------------------------
# Tab 4: Investment Classification
# ----------------------------------------------------------------------------
with tab4:
    clf = load_classifier()
    results = clf.classify_latest(load_all())
    icons = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
    if not results:
        st.info("Not enough history to classify.")
    else:
        cols = st.columns(len(results))
        for col, r in zip(cols, results):
            col.metric(r["ticker"], f"{icons[r['label']]} {r['label']}", f"score {r['score']}/10",
                       delta_color="off")
        sub = pd.DataFrame([{"Ticker": r["ticker"], **r["sub_scores"]} for r in results])
        fig = go.Figure()
        for factor, color in zip(["Return", "Trend", "RSI", "Volatility", "Sharpe"],
                                 [TEAL, AMBER, PURPLE, PINK, "#60A5FA"]):
            fig.add_trace(go.Bar(name=factor, x=sub["Ticker"], y=sub[factor], marker_color=color))
        fig.update_layout(barmode="group", title="Sub-scores by factor (0-10)", **LAYOUT)
        st.plotly_chart(fig)
        st.subheader("Why each rating?")
        for r in results:
            with st.expander(f"{icons[r['label']]} {r['ticker']}: {r['label']} ({r['score']}/10)"):
                st.write(r["explanation"])
                if "model_probabilities" in r:
                    st.write("Random Forest probabilities:", r["model_probabilities"])
        st.caption("Score = 30% Return + 20% Trend + 15% RSI + 15% Volatility + 20% Sharpe. "
                   "High >= 7, Medium 4-7, Low < 4. " + DISCLAIMER)

# ----------------------------------------------------------------------------
# Tab 5: Model Explanations
# ----------------------------------------------------------------------------
with tab5:
    fm, cm = load_forecaster_metrics(), load_classifier_metrics()
    st.header("Model 1: Spark MLlib Gradient Boosted Trees (forecasting)")
    st.markdown(
        f"- **Task:** predict the next trading day's closing price.\n"
        f"- **Input:** {len(LAG_BASE_COLUMNS) * LOOKBACK_DAYS} features = {len(LAG_BASE_COLUMNS)} "
        f"columns ({', '.join(LAG_BASE_COLUMNS)}) x {LOOKBACK_DAYS} lagged days. Prices are divided "
        "by yesterday's close, volume by its 30-day average, so one model works for every stock.\n"
        f"- **Algorithm:** {GBT_MAX_ITER} trees, depth {GBT_MAX_DEPTH}, learning rate "
        f"{GBT_LEARNING_RATE}, subsampling {GBT_SUBSAMPLING_RATE}. Each tree corrects the errors "
        "of the previous ones.\n"
        "- **Split:** chronological 80/10/10 by date (no peeking into the future).\n"
        "- **Multi-day forecasts:** predicted day is added to the history and the model runs again.")
    if fm:
        rows = []
        for name, key in (("Train", "train"), ("Validation", "validation"), ("Test", "test")):
            s = fm[key]
            rows.append({"Set": name, "RMSE ($)": round(s["rmse"], 2), "MAE ($)": round(s["mae"], 2),
                         "R²": round(s["r2"], 4), "Mean error (%)": round(s["mape_pct"], 2)})
        b = fm["test"]["baseline"]
        rows.append({"Set": "Test, naive baseline (tomorrow = today)", "RMSE ($)": round(b["rmse"], 2),
                     "MAE ($)": round(b["mae"], 2), "R²": round(b["r2"], 4),
                     "Mean error (%)": round(b["mape_pct"], 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(f"Directional accuracy on test data: {fm['test']['directional_accuracy_pct']:.1f}%. "
                   "R² is high for any price model because prices change slowly day to day; compare "
                   "with the baseline row to judge real skill.")
        imp = pd.DataFrame(fm["top_features"]).sort_values("importance")
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=TEAL))
        fig.update_layout(title="Top 15 most important features", **LAYOUT)
        st.plotly_chart(fig)
    else:
        st.info("Train the forecaster to see its performance (`python main.py`, option 4).")
    with st.expander(f"All {len(LAG_BASE_COLUMNS) * LOOKBACK_DAYS} forecasting features"):
        feats = feature_column_names()
        st.dataframe(pd.DataFrame({
            "Feature": feats,
            "Meaning": [f"{f.split('_')[0]} price/volume {f.split('_')[-1]} trading day(s) ago, scaled"
                        for f in feats]}), hide_index=True)

    st.header("Model 2: Random Forest (investment classification)")
    st.markdown(f"Uses **{len(FEATURE_NAMES)} features** computed from the last 90 trading days. "
                "Labels come from the composite score formula, so the forest learns to reproduce "
                "it and also provides probabilities and feature importances.")
    st.dataframe(pd.DataFrame({"Feature": FEATURE_NAMES,
                               "Meaning": [FEATURE_DESCRIPTIONS[f] for f in FEATURE_NAMES]}),
                 hide_index=True)
    if cm:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{cm['accuracy']:.3f}")
        c2.metric("Precision", f"{cm['precision']:.3f}")
        c3.metric("Recall", f"{cm['recall']:.3f}")
        c4.metric("F1", f"{cm['f1']:.3f}")
        imp = pd.DataFrame(cm["feature_importances"]).sort_values("importance").tail(10)
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=PURPLE))
        fig.update_layout(title="Top 10 classifier features", **LAYOUT)
        st.plotly_chart(fig)
    st.caption(DISCLAIMER)
