"""
The chatbot "brain" (no Streamlit code here, so it is easy to test).

Flow for every message:
  1. detect_intent()  -> what does the user want?
  2. run the right tool: SQLite query / GBT forecast / classifier / Llama
  3. return a ChatResponse (text + optional table + chart + follow-up ideas)

The assistant never invents numbers: all prices, indicators and forecasts come
from the database and the trained models. Llama is only used to explain concepts.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot.charts import (  # noqa: E402
    compare_chart_base64, prediction_chart_base64, price_chart_base64,
)
from chatbot.intent_detector import detect_intent  # noqa: E402
from config.config import (  # noqa: E402
    ASSISTANT_NAME, COMPANY_NAMES, DATA_SOURCE_PATH, DISCLAIMER, FORECAST_DAYS,
    OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TIMEOUT, get_logger,
)
from ml_models.investment_classifier import (  # noqa: E402
    InvestmentClassifier, compute_features, composite_score, score_to_label,
)
from sql_interface.database_manager import DatabaseManager  # noqa: E402

logger = get_logger("assistant")

GLOSSARY = {
    "rsi": ("**RSI (Relative Strength Index)** measures how fast a price has been moving, on a 0-100 "
            "scale. Above 70 is usually called *overbought* (it may be due for a pullback); below 30 "
            "is *oversold* (it may be due for a bounce). Around 50 is neutral. It is calculated from "
            "the average gain versus the average loss over the last 14 days."),
    "moving average": ("A **moving average (MA)** is the average closing price over the last N days "
                       "(for example 7, 30 or 90). It smooths out daily noise. When a short MA (7-day) "
                       "is above a longer one (30-day), the recent trend is up; below means down."),
    "volatility": ("**Volatility** shows how much a price jumps around. High volatility means bigger "
                   "swings, so more risk (and more potential reward). It is usually measured with the "
                   "standard deviation of prices or returns."),
    "sharpe": ("The **Sharpe ratio** compares return with risk: average return divided by the "
               "standard deviation of returns. Higher is better, because you earned more per unit of "
               "risk."),
    "drawdown": ("**Drawdown** is the fall from a previous peak to a later low. *Maximum drawdown* "
                 "is the worst such fall, and shows how painful holding the stock could have been."),
    "diversif": ("**Diversification** means spreading money across different assets so one bad "
                 "investment hurts less. Stocks that do not move together reduce the overall risk."),
    "gradient": ("**Gradient Boosted Trees (GBT)** build many small decision trees one after "
                 "another; each new tree tries to fix the mistakes of the previous ones. Together they "
                 "make a strong prediction. This project uses Spark MLlib's GBT to forecast prices."),
    "bull": ("A **bull market** is a period of rising prices and optimism; a **bear market** is a "
             "period of falling prices (commonly a drop of 20% or more) and pessimism."),
}

SYSTEM_PROMPT = (
    f"You are {ASSISTANT_NAME}, a friendly, clear stock-market assistant inside an educational "
    "data-science project. Explain finance and investing concepts in simple language, with a short "
    "example when helpful. Keep answers under 180 words. Use only the data given in the context for "
    "any numbers about specific stocks; never invent prices. You are not a financial advisor: never "
    "tell the user to buy or sell, and remind them this is educational. If the question is not about "
    "finance, investing, data or this project, politely say you focus on stock-market topics."
)


@dataclass
class ChatResponse:
    """Everything the UI needs to display one assistant answer."""
    text: str
    kind: str = "text"                       # prediction | data | classify | compare | general | info | error
    table: Optional[pd.DataFrame] = None
    chart_b64: Optional[str] = None
    followups: List[str] = field(default_factory=list)
    ticker: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def get_data_source():
    """'yahoo', 'synthetic' or 'unknown' (so the UI can warn about demo data)."""
    if os.path.exists(DATA_SOURCE_PATH):
        try:
            with open(DATA_SOURCE_PATH) as f:
                return json.load(f).get("source", "unknown")
        except (OSError, ValueError):
            pass
    return "unknown"


class OllamaClient:
    """Thin wrapper around the Ollama Python client (Llama 3.2)."""

    def __init__(self, host=OLLAMA_HOST, model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT):
        self.host, self.model, self.timeout = host, model, timeout

    def is_available(self):
        try:
            import requests
            requests.get(f"{self.host}/api/version", timeout=2).raise_for_status()
            return True
        except Exception:
            return False

    def chat(self, messages):
        import ollama
        client = ollama.Client(host=self.host, timeout=self.timeout)
        reply = client.chat(model=self.model, messages=messages)
        return reply["message"]["content"].strip()


class InvestmentAssistant:
    """Understands a question, runs the right tool and builds the answer."""

    def __init__(self, db=None, forecaster_loader=None, llm=None):
        self.db = db or DatabaseManager()
        self._forecaster_loader = forecaster_loader
        self._forecaster = None
        self._forecaster_error = None
        self.llm = llm or OllamaClient()
        self.classifier = InvestmentClassifier()
        self._classifier_loaded = False
        self._tickers = None

    # ------------------------------------------------------------- resources
    @property
    def tickers(self):
        if self._tickers is None:
            self._tickers = self.db.get_tickers()
        return self._tickers

    def _get_forecaster(self):
        if self._forecaster is None and self._forecaster_error is None:
            try:
                if self._forecaster_loader is None:
                    raise RuntimeError("No forecaster loader configured.")
                self._forecaster = self._forecaster_loader()
            except Exception as error:
                logger.warning("Forecaster unavailable: %s", error)
                self._forecaster_error = str(error)
        return self._forecaster

    def _get_classifier(self):
        if not self._classifier_loaded:
            try:
                self.classifier.load()
            except Exception as error:
                logger.warning("Classifier model not loaded (scores still work): %s", error)
            self._classifier_loaded = True
        return self.classifier

    def _all_data(self):
        frames = [self.db.get_stock_data(t) for t in self.tickers]
        return pd.concat(frames, ignore_index=True)

    # -------------------------------------------------------------- main API
    def respond(self, message, context=None):
        """Answer one message. `context` (a dict) is updated with the last ticker/days."""
        context = context if context is not None else {}
        try:
            intent = detect_intent(message, self.tickers, context.get("last_ticker"))
            handler = {
                "PREDICT": self._predict, "DATA": self._data, "CLASSIFY": self._classify,
                "COMPARE": self._compare, "GENERAL": self._general,
                "GREETING": self._greeting, "HELP": self._help, "OFF_TOPIC": self._off_topic,
            }[intent.name]
            response = handler(intent, message, context)
            if response.ticker:
                context["last_ticker"] = response.ticker
            if intent.days:
                context["last_days"] = intent.days
            return response
        except Exception as error:   # never crash the chat window
            logger.exception("Error while answering")
            return ChatResponse(
                f"Sorry, something went wrong while handling that ({error}). "
                "Please try rephrasing, or check that the data pipeline has been run.",
                kind="error", followups=self.starter_questions()[:2])

    # --------------------------------------------------------------- helpers
    def starter_questions(self):
        t = self.tickers[0] if self.tickers else "AAPL"
        t2 = self.tickers[1] if len(self.tickers) > 1 else t
        return [f"Predict {t} next 7 days", f"Show {t2} latest data",
                "Rate all stocks", "What is RSI?"]

    def _name(self, ticker):
        return COMPANY_NAMES.get(ticker, ticker)

    def _unsupported_reply(self, intent):
        listed = ", ".join(self.tickers)
        bad = ", ".join(intent.unsupported)
        return ChatResponse(
            f"I don't have data for **{bad}**. I can analyse: **{listed}**. "
            "Try one of those, for example:",
            kind="info", followups=self.starter_questions())

    def _need_ticker(self, what):
        return ChatResponse(
            f"Which stock should I {what}? I know **{', '.join(self.tickers)}**.",
            kind="info", followups=[f"{what.capitalize()} {t}" for t in self.tickers[:3]])

    # -------------------------------------------------------------- handlers
    def _greeting(self, intent, message, context):
        return ChatResponse(
            f"Hi, I'm **{ASSISTANT_NAME}**, your market analyst. I can forecast prices with a Spark "
            "ML model, pull data and indicators, rate stocks, and explain finance concepts. "
            "What would you like to explore?", kind="info", followups=self.starter_questions())

    def _help(self, intent, message, context):
        t = self.tickers[0] if self.tickers else "AAPL"
        return ChatResponse(
            "Here is what I can do:\n\n"
            f"- **Forecast**: \"Predict {t} next 7 days\" (1-30 days)\n"
            f"- **Data**: \"Show {t} latest data\", \"Tell me about {t}\"\n"
            "- **Ratings**: \"Rate all stocks\", \"Is MSFT a good investment?\"\n"
            "- **Compare**: \"Compare AAPL and MSFT\"\n"
            "- **Learn**: \"What is RSI?\", \"Explain moving averages\"\n\n"
            f"Stocks available: **{', '.join(self.tickers)}**. I remember the stock we were "
            "discussing, so you can follow up with \"what about 10 days?\".",
            kind="info", followups=self.starter_questions())

    def _off_topic(self, intent, message, context):
        return ChatResponse(
            "That's outside my area. I focus on stocks, indicators, forecasts and investing "
            "concepts. Here are a few things I can help with:",
            kind="info", followups=self.starter_questions())

    def _data(self, intent, message, context):
        if intent.unsupported:
            return self._unsupported_reply(intent)
        if not intent.tickers:
            return self._need_ticker("show data for")
        ticker = intent.tickers[0]
        df = self.db.get_stock_data(ticker)
        if df.empty:
            return ChatResponse(f"I found no data for {ticker}.", kind="error")
        last, prev = df.iloc[-1], df.iloc[-2]
        change = last["close"] / prev["close"] - 1
        rsi = last["rsi"]
        rsi_note = ("overbought (above 70)" if rsi > 70 else "oversold (below 30)" if rsi < 30
                    else "in the neutral zone")
        trend_short = "above" if last["ma_7"] > last["ma_30"] else "below"
        trend_long = "above" if last["ma_30"] > last["ma_90"] else "below"
        text = (
            f"**{self._name(ticker)} ({ticker})** closed at **${last['close']:,.2f}** on "
            f"{last['date']:%b %d, %Y} ({change:+.2%} vs the previous day).\n\n"
            f"- RSI is **{rsi:.0f}**, which is {rsi_note}.\n"
            f"- The 7-day average is {trend_short} the 30-day average, and the 30-day average is "
            f"{trend_long} the 90-day average.\n"
            f"- 30-day volatility: **${last['volatility']:.2f}** (std. dev. of price).\n\n"
            "Latest 10 trading days:")
        table = df.tail(10).iloc[::-1][
            ["date", "open", "high", "low", "close", "volume", "ma_7", "ma_30", "rsi"]].copy()
        table["date"] = table["date"].dt.strftime("%Y-%m-%d")
        table = table.round(2).rename(columns=str.title).reset_index(drop=True)
        table = table.rename(columns={"Ma_7": "MA 7", "Ma_30": "MA 30", "Rsi": "RSI"})
        return ChatResponse(
            text, kind="data", table=table, chart_b64=price_chart_base64(df, ticker), ticker=ticker,
            followups=[f"Predict {ticker} next 7 days", f"Is {ticker} a good investment?",
                       f"What is RSI?"])

    def _predict(self, intent, message, context):
        if intent.unsupported:
            return self._unsupported_reply(intent)
        if not intent.tickers:
            return self._need_ticker("predict")
        ticker, days = intent.tickers[0], intent.days or FORECAST_DAYS
        forecaster = self._get_forecaster()
        if forecaster is None:
            return ChatResponse(
                "The forecasting model is not available yet "
                f"({self._forecaster_error}). Train it first with `python main.py` "
                "(option 4), then ask me again. I can still show you data in the meantime.",
                kind="error", ticker=ticker, followups=[f"Show {ticker} latest data"])
        history = self.db.get_stock_data(ticker)
        forecast = forecaster.predict_future(history, ticker, days)
        last_close = history["close"].iloc[-1]
        end = forecast.iloc[-1]
        direction = "rise" if end["Change_Pct"] > 0 else "fall"
        test = forecaster.metrics.get("test", {})
        reliability = ""
        if test:
            base = test.get("baseline", {})
            beats = test.get("rmse", 1e9) < base.get("rmse", 0)
            reliability = (
                f"\n\n**How reliable is this?** On held-out test data the model's average 1-day "
                f"error was **{test['mape_pct']:.2f}%**"
                + (f" (a naive 'tomorrow = today' guess: {base['mape_pct']:.2f}%). "
                   if base else ". ")
                + ("The model beat that baseline. " if beats else
                   "The model did not beat that baseline, so treat this as a rough estimate. ")
                + "Errors grow with each extra day.")
        text = (
            f"**{self._name(ticker)} ({ticker}) {days}-day forecast**\n\n"
            f"Last close: **${last_close:,.2f}**. The model expects the price to **{direction}** to "
            f"about **${end['Predicted_Close']:,.2f}** by {end['Date']:%b %d} "
            f"({end['Change_Pct']:+.2f}%), with a typical range of "
            f"${end['Lower']:,.2f} to ${end['Upper']:,.2f}.{reliability}\n\n_{DISCLAIMER}_")
        table = forecast.copy()
        table["Date"] = table["Date"].dt.strftime("%Y-%m-%d")
        table["Predicted_Close"] = table["Predicted_Close"].map("{:,.2f}".format)
        table["Change_Pct"] = table["Change_Pct"].map("{:+.2f}".format)
        table["Range"] = table.apply(lambda r: f"${r['Lower']:,.2f} - ${r['Upper']:,.2f}", axis=1)
        table = table[["Date", "Predicted_Close", "Change_Pct", "Range"]].rename(
            columns={"Predicted_Close": "Predicted Close ($)", "Change_Pct": "Change vs last (%)"})
        return ChatResponse(
            text, kind="prediction", table=table, ticker=ticker,
            chart_b64=prediction_chart_base64(history, forecast, ticker),
            followups=[f"Predict {ticker} next {14 if days <= 7 else 7} days",
                       f"Is {ticker} a good investment?", f"Show {ticker} latest data"])

    def _classify(self, intent, message, context):
        if intent.unsupported:
            return self._unsupported_reply(intent)
        clf = self._get_classifier()
        results = clf.classify_latest(self._all_data())
        if not results:
            return ChatResponse("Not enough history to rate the stocks yet.", kind="error")
        icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
        if intent.tickers:
            r = next((x for x in results if x["ticker"] == intent.tickers[0]), None)
            if r is None:
                return self._need_ticker("rate")
            sub = pd.DataFrame({"Factor": list(r["sub_scores"]), "Sub-score (0-10)":
                                list(r["sub_scores"].values())})
            text = (f"{icon[r['label']]} **{r['ticker']}: {r['label']} potential "
                    f"(score {r['score']}/10)**\n\n{r['explanation']}\n\n"
                    f"_The score blends five factors (weights: return 30%, trend 20%, RSI 15%, "
                    f"volatility 15%, Sharpe 20%). {DISCLAIMER}_")
            return ChatResponse(text, kind="classify", table=sub, ticker=r["ticker"],
                                followups=[f"Predict {r['ticker']} next 7 days",
                                           f"Show {r['ticker']} latest data", "Rate all stocks"])
        table = pd.DataFrame([{
            "Rank": i + 1, "Ticker": r["ticker"], "Rating": f"{icon[r['label']]} {r['label']}",
            "Score": r["score"], "90d Return": f"{r['features']['total_return']:+.1%}",
            "RSI": round(r["features"]["current_rsi"]), } for i, r in enumerate(results)])
        top = results[0]
        text = (f"Here is how the stocks rank on my composite score (0-10), based on the last 90 "
                f"trading days. **{top['ticker']}** leads with {top['score']}/10.\n\n"
                f"_{DISCLAIMER}_")
        return ChatResponse(text, kind="classify", table=table, ticker=None,
                            followups=[f"Is {top['ticker']} a good investment?",
                                       f"Predict {top['ticker']} next 7 days",
                                       f"Compare {results[0]['ticker']} and {results[-1]['ticker']}"])

    def _compare(self, intent, message, context):
        tickers = intent.tickers
        frames = {t: self.db.get_stock_data(t) for t in tickers}
        rows = []
        for t, df in frames.items():
            window = df.tail(90)
            f = compute_features(window)
            score, _ = composite_score(f)
            rows.append({
                "Ticker": t, "Close ($)": round(df["close"].iloc[-1], 2),
                "30d return": f"{f['return_30d']:+.1%}", "90d return": f"{f['total_return']:+.1%}",
                "RSI": round(f["current_rsi"]), "Daily volatility": f"{f['volatility_pct']:.1%}",
                "Max drawdown": f"{f['max_drawdown']:.1%}", "Score": round(score, 1),
                "Rating": score_to_label(score)})
        table = pd.DataFrame(rows)
        best = max(rows, key=lambda r: r["Score"])
        text = (f"Side-by-side comparison of **{' vs '.join(tickers)}** over the last 90 trading "
                f"days. **{best['Ticker']}** has the higher composite score ({best['Score']}/10), "
                f"but the best choice depends on your risk tolerance.\n\n_{DISCLAIMER}_")
        return ChatResponse(text, kind="compare", table=table, ticker=tickers[0],
                            chart_b64=compare_chart_base64(frames),
                            followups=[f"Predict {best['Ticker']} next 7 days",
                                       f"Show {tickers[-1]} latest data"])

    def _snapshot(self):
        """One line per stock with the latest numbers, given to Llama as context."""
        try:
            latest = self.db.get_latest_prices()
            return "; ".join(f"{r.ticker}: close ${r.close:.2f}, RSI {r.rsi:.0f}"
                             for r in latest.itertuples())
        except Exception:
            return ""

    def _glossary_answer(self, message):
        lower = message.lower()
        for key, answer in GLOSSARY.items():
            if key in lower:
                return answer
        if "average" in lower:
            return GLOSSARY["moving average"]
        return None

    def _general(self, intent, message, context):
        history = context.get("history", [])[-6:]
        messages = [{"role": "system",
                     "content": SYSTEM_PROMPT + f"\nLatest data: {self._snapshot()}"}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history
                     if m.get("content")]
        messages.append({"role": "user", "content": message})
        try:
            if not self.llm.is_available():
                raise ConnectionError("Ollama is not running")
            answer = self.llm.chat(messages)
            return ChatResponse(answer, kind="general", followups=self.starter_questions()[:3])
        except Exception as error:
            logger.warning("LLM unavailable: %s", error)
            fallback = self._glossary_answer(message)
            if fallback:
                return ChatResponse(
                    fallback + "\n\n_(Answered from my built-in glossary because the Llama model "
                    "is offline. Start Ollama for full explanations.)_",
                    kind="general", followups=self.starter_questions()[:3])
            return ChatResponse(
                "I'd love to answer that in detail, but my language model (Llama via Ollama) isn't "
                "running. Start the Ollama app (or run `ollama serve`), or ask me about prices, forecasts or "
                "ratings, which work without it.", kind="error",
                followups=self.starter_questions()[:3])
