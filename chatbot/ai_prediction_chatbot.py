"""
Streamlit chatbot UI - "FinSight AI", the AI investment assistant.

Run:  streamlit run chatbot/ai_prediction_chatbot.py --server.port 8502
Then open http://localhost:8502

This file only draws the interface. All the thinking happens in chatbot/assistant.py.
"""

import base64
import os
import sys
from datetime import datetime

import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot.assistant import InvestmentAssistant  # noqa: E402
from config.config import ASSISTANT_NAME, DISCLAIMER, OLLAMA_MODEL  # noqa: E402
from ml_models.spark_gbt_forecaster import SparkGBTForecaster, load_forecaster_metrics  # noqa: E402
from sql_interface.database_manager import DatabaseManager  # noqa: E402
from utils.spark_session import get_spark  # noqa: E402

st.set_page_config(page_title=f"{ASSISTANT_NAME} | Investment Assistant", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 80% -10%, #12324a 0%, #0B1424 55%); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 3.6rem; max-width: 1000px; }
[data-testid="stSidebar"] .stButton { width: 100%; }

/* Sidebar */
[data-testid="stSidebar"] { background: #0D1A2E; border-right: 1px solid #1F3350; }
[data-testid="stSidebar"] .stButton > button {
  width: 100%; text-align: left; justify-content: flex-start; background: #12233C;
  border: 1px solid #1F3350; color: #CFE0F5; border-radius: 10px; padding: 0.45rem 0.8rem;
  font-size: 0.86rem; transition: all .15s ease; }
[data-testid="stSidebar"] .stButton > button:hover { border-color: #2DD4BF; color: #2DD4BF;
  transform: translateX(2px); }
.side-title { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.05rem; color: #E6EDF7; }
.side-group { color: #8FA3BF; font-size: .72rem; letter-spacing: .09em; text-transform: uppercase;
  margin: 1rem 0 .3rem 0; font-weight: 600; }
.model-card { background: linear-gradient(135deg,#12324a,#12233C); border: 1px solid #1F3F5E;
  border-radius: 12px; padding: .8rem .9rem; font-size: .8rem; color: #CFE0F5; line-height: 1.5; }
.model-card b { color: #2DD4BF; }
.status-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }

/* Hero */
.hero { padding: 1.2rem 0 .4rem 0; }
.hero h1 { font-family: 'Sora', sans-serif; font-size: 2.3rem; margin: 0; line-height: 1.15;
  background: linear-gradient(90deg,#2DD4BF,#60A5FA); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent; }
.hero p { color: #9FB3CE; font-size: 1.02rem; margin-top: .5rem; }
.tcard { background: #12233C; border: 1px solid #1F3350; border-radius: 14px; padding: .8rem 1rem;
  transition: transform .15s ease, border-color .15s ease; }
.tcard:hover { transform: translateY(-3px); border-color: #2DD4BF; }
.tcard .sym { color: #8FA3BF; font-size: .75rem; font-weight: 600; letter-spacing: .06em; }
.tcard .px { font-family: 'Sora', sans-serif; font-size: 1.25rem; color: #E6EDF7; font-weight: 700; }
.up { color: #34D399; font-size: .82rem; font-weight: 600; }
.down { color: #F87171; font-size: .82rem; font-weight: 600; }

/* Chat bubbles */
[data-testid="stChatMessage"] { background: #12233C; border: 1px solid #1F3350; border-radius: 16px;
  padding: .9rem 1.1rem; margin-bottom: .7rem; animation: pop .25s ease; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: linear-gradient(135deg,#0f766e,#155e75); border-color: #14B8A6; }
@keyframes pop { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }

/* Follow-up chips */
div[data-testid="stHorizontalBlock"] .stButton > button { border-radius: 999px; background: #0F2036;
  border: 1px solid #2DD4BF55; color: #9FEFE3; font-size: .8rem; padding: .25rem .8rem; }
div[data-testid="stHorizontalBlock"] .stButton > button:hover { background:#2DD4BF; color:#0B1424; }
.disclaimer { color: #6F86A6; font-size: .72rem; text-align: center; margin-top: .6rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Cached resources (created once, then reused)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Starting the Spark ML engine (first forecast takes ~20 seconds)...")
def load_forecaster():
    forecaster = SparkGBTForecaster(get_spark("Chatbot", driver_memory="2g"))
    forecaster.load_model()
    return forecaster


@st.cache_resource
def get_assistant():
    return InvestmentAssistant(forecaster_loader=load_forecaster)


@st.cache_data(ttl=30)
def ollama_status():
    return get_assistant().llm.is_available()


@st.cache_data(ttl=300)
def latest_prices():
    return DatabaseManager().get_latest_prices()


@st.cache_data(ttl=300)
def data_range():
    return DatabaseManager().get_date_range()


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "context" not in st.session_state:
    st.session_state.context = {}
if "pending" not in st.session_state:
    st.session_state.pending = None


def ask(text):
    """Button callback: queue a question to be answered on the next run."""
    st.session_state.pending = text


def clear_chat():
    st.session_state.messages = []
    st.session_state.context = {}


db = DatabaseManager()
if not db.exists():
    st.error("No data found yet. Run the pipeline first: `python main.py` (options 1-4), "
             "or choose 'Generate sample data' for an offline demo.")
    st.stop()

assistant = get_assistant()
tickers = assistant.tickers
t1, t2 = tickers[0], tickers[min(1, len(tickers) - 1)]
t3 = tickers[min(2, len(tickers) - 1)]

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<div class='side-title'>📈 {ASSISTANT_NAME}</div>"
                "<div style='color:#8FA3BF;font-size:.8rem'>Your AI market analyst</div>",
                unsafe_allow_html=True)
    online = ollama_status()
    color = "#34D399" if online else "#F59E0B"
    label = f"Llama ({OLLAMA_MODEL}) online" if online else "Llama offline (glossary mode)"
    st.markdown(f"<div style='margin-top:.6rem;font-size:.8rem;color:#CFE0F5'>"
                f"<span class='status-dot' style='background:{color}'></span>{label}</div>",
                unsafe_allow_html=True)

    st.markdown("<div class='side-group'>🔮 Predictions</div>", unsafe_allow_html=True)
    for q in (f"Predict {t1} next 7 days", f"Show {t2} forecast for 5 days",
              f"{t3} prediction next 10 days"):
        st.button(q, key=f"s_{q}", on_click=ask, args=(q,))
    st.markdown("<div class='side-group'>📊 Data</div>", unsafe_allow_html=True)
    for q in (f"Show {t3} latest data", f"Get {tickers[min(3, len(tickers)-1)]} data"):
        st.button(q, key=f"s_{q}", on_click=ask, args=(q,))
    st.markdown("<div class='side-group'>🏅 Ratings</div>", unsafe_allow_html=True)
    for q in ("Rate all stocks", f"Compare {t1} and {t2}"):
        st.button(q, key=f"s_{q}", on_click=ask, args=(q,))
    st.markdown("<div class='side-group'>💬 Learn</div>", unsafe_allow_html=True)
    for q in ("What is RSI?", "Explain moving averages"):
        st.button(q, key=f"s_{q}", on_click=ask, args=(q,))

    st.markdown("<div class='side-group'>🧠 Model</div>", unsafe_allow_html=True)
    metrics = load_forecaster_metrics()
    start, end = data_range()
    if metrics:
        t = metrics["test"]
        card = (f"<b>Model:</b> Spark MLlib GBT<br><b>Test error:</b> {t['mape_pct']:.2f}% "
                f"(1 day) &middot; <b>R²:</b> {t['r2']:.3f}<br>"
                f"<b>Data:</b> {start} to {end}")
    else:
        card = "<b>Model:</b> not trained yet<br>Run <code>python main.py</code>, option 4"
    st.markdown(f"<div class='model-card'>{card}</div>", unsafe_allow_html=True)
    st.write("")
    st.button("🗑️ Clear conversation", on_click=clear_chat, key="clear")

# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
if not st.session_state.messages:
    st.markdown(
        f"<div class='hero'><h1>Hi, I'm {ASSISTANT_NAME} 👋</h1>"
        "<p>Ask me to forecast a stock, dig into its indicators, rate your options, or explain "
        "a finance concept. Everything I say comes from real data and trained models.</p></div>",
        unsafe_allow_html=True)
    prices = latest_prices()
    cols = st.columns(len(prices))
    for col, row in zip(cols, prices.itertuples()):
        cls = "up" if row.daily_return >= 0 else "down"
        arrow = "▲" if row.daily_return >= 0 else "▼"
        col.markdown(
            f"<div class='tcard'><div class='sym'>{row.ticker}</div>"
            f"<div class='px'>${row.close:,.2f}</div>"
            f"<div class='{cls}'>{arrow} {row.daily_return:+.2%}</div></div>",
            unsafe_allow_html=True)
    st.markdown("<div style='margin:1.1rem 0 .4rem 0;color:#8FA3BF;font-size:.85rem'>"
                "Try one of these to get started:</div>", unsafe_allow_html=True)
    starters = assistant.starter_questions()
    cols = st.columns(len(starters))
    for i, (col, q) in enumerate(zip(cols, starters)):
        col.button(q, key=f"starter_{i}", on_click=ask, args=(q,))


def render_message(msg, index, is_last):
    avatar = "🙂" if msg["role"] == "user" else "📈"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("table") is not None:
            st.dataframe(msg["table"], hide_index=True)
        if msg.get("chart"):
            st.image(base64.b64decode(msg["chart"]))
        if is_last and msg.get("followups"):
            cols = st.columns(len(msg["followups"]))
            for i, (col, q) in enumerate(zip(cols, msg["followups"])):
                col.button(q, key=f"fu_{index}_{i}", on_click=ask, args=(q,))


last_index = len(st.session_state.messages) - 1
for i, m in enumerate(st.session_state.messages):
    render_message(m, i, is_last=(i == last_index and m["role"] == "assistant"))

# ----------------------------------------------------------------------------
# Handle a new question (typed or from a button)
# ----------------------------------------------------------------------------
typed = st.chat_input(f"Ask {ASSISTANT_NAME} about stock predictions, data, or investing...")
query = typed or st.session_state.pending
st.session_state.pending = None

if query:
    query = query.strip()[:500]
    with st.chat_message("user", avatar="🙂"):
        st.markdown(query)
    with st.chat_message("assistant", avatar="📈"):
        with st.spinner(f"{ASSISTANT_NAME} is crunching the numbers..."):
            ctx = st.session_state.context
            ctx["history"] = [{"role": m["role"], "content": m["content"]}
                              for m in st.session_state.messages]
            response = assistant.respond(query, ctx)
    st.session_state.messages.append(
        {"role": "user", "content": query, "time": datetime.now().strftime("%H:%M")})
    st.session_state.messages.append(
        {"role": "assistant", "content": response.text, "table": response.table,
         "chart": response.chart_b64, "followups": response.followups, "kind": response.kind})
    st.rerun()

st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)
