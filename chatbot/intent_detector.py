"""
Intent detection: understand WHAT the user wants and WHICH stock / how many days.

Rule-based on purpose: it is fast, free, predictable and easy to debug.
(Anything we cannot classify goes to the Llama model as a general question.)

Intents
-------
PREDICT   - "Predict AAPL next 7 days", "Forecast Tesla for 5 days"
DATA      - "Show GOOGL latest data", "Get AMZN data", "Tell me about TSLA"
CLASSIFY  - "Is MSFT a good investment?", "Rate all stocks"
COMPARE   - "Compare AAPL and MSFT"
GENERAL   - "What is RSI?", "Explain moving averages"
GREETING, HELP, OFF_TOPIC
"""

import os
import re
import sys
from dataclasses import dataclass, field
from typing import List, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DEFAULT_TICKERS, FORECAST_DAYS  # noqa: E402

MAX_FORECAST_DAYS = 30

COMPANY_ALIASES = {
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL", "alphabet": "GOOGL",
    "amazon": "AMZN", "tesla": "TSLA",
}

# Upper-case words that look like tickers but are finance/tech terms
NOT_TICKERS = {
    "RSI", "MA", "ML", "AI", "ETF", "IPO", "SMA", "EMA", "GBT", "LLM", "USD", "EPS", "PE",
    "ROI", "CEO", "API", "SQL", "NYSE", "FAQ", "VS", "OK", "US", "UK", "I", "A", "AND", "OR",
    "THE", "FOR", "ALL", "NEXT", "SHOW", "GET", "DATA", "WHAT", "IS", "ARE", "TELL", "ME",
    "ABOUT", "DAYS", "DAY", "WEEK", "BUY", "SELL", "HOLD", "HI", "HELP", "NOW", "TO", "OF",
    "ON", "IN", "IT", "MY", "DO", "CAN", "HOW", "WHY", "WHO", "WHEN", "TOP", "BEST", "RATE",
}

FINANCE_WORDS = {
    "stock", "stocks", "share", "shares", "price", "prices", "market", "invest", "investing",
    "investment", "investor", "portfolio", "dividend", "rsi", "moving average", "average",
    "volatility", "sharpe", "return", "returns", "trend", "bull", "bear", "forecast", "predict",
    "prediction", "buy", "sell", "hold", "risk", "trading", "trader", "candle", "volume",
    "indicator", "technical", "etf", "fund", "equity", "earnings", "revenue", "profit",
    "overbought", "oversold", "drawdown", "diversif", "finance", "financial", "economy",
    "inflation", "interest rate", "nasdaq", "dow", "s&p", "ticker", "gbt", "model", "accuracy",
    "chart", "graph", "data", "compare", "option", "options", "bond", "bonds", "crypto",
    "bitcoin", "mutual", "savings", "compound", "p/e", "pe ratio", "market cap", "hedge",
    "short sell", "leverage", "liquidity", "asset", "assets", "bank", "capital", "valuation",
}

PREDICT_WORDS = ("predict", "prediction", "forecast", "projection", "project ", "future",
                 "will go", "will it go", "going to be", "expected price", "price target",
                 "outlook", "next week", "tomorrow", "will rise", "will fall")
CLASSIFY_WORDS = ("good investment", "worth buying", "should i buy", "should i invest",
                  "should i sell", "invest in", "investment potential", "classify", "classification",
                  "rate ", "rating", "rank", "ranking", "best stock", "safest", "riskiest",
                  "buy or sell", "buy or hold", "is it a good", "good stock", "recommend",
                  "score", "high potential", "worth investing")
DATA_WORDS = ("show", "data", "latest", "recent", "price", "history", "historical", "get ",
              "tell me about", "overview", "details", "info", "summary", "indicators",
              "current", "quote", "how is", "how's", "what is the price", "ohlc")
COMPARE_WORDS = ("compare", " vs ", "versus", "difference between", "which is better")
GREETINGS = ("hi", "hello", "hey", "hola", "good morning", "good evening", "good afternoon",
             "namaste", "yo", "sup")
HELP_WORDS = ("help", "what can you do", "how do you work", "capabilities", "commands",
              "what do you do", "how to use", "examples")


@dataclass
class Intent:
    """The result of analysing one user message."""
    name: str
    tickers: List[str] = field(default_factory=list)
    days: Optional[int] = None
    unsupported: List[str] = field(default_factory=list)   # ticker-like words we have no data for
    used_context: bool = False                              # True if the ticker came from history


def extract_days(text):
    """Find the number of days: 'next 7 days', 'for 5 days', 'a week', '2 weeks', '10-day'."""
    t = text.lower()
    m = re.search(r"(\d+)\s*(?:-|\s)?\s*(?:trading\s+)?(?:day|days|d)\b", t)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s*(?:-|\s)?\s*weeks?\b", t)
    if m:
        return int(m.group(1)) * 7
    if re.search(r"\b(a|one|next)\s+week\b", t):
        return 7
    if re.search(r"\b(two)\s+weeks\b", t):
        return 14
    if "tomorrow" in t:
        return 1
    if re.search(r"\b(a|one|next)\s+month\b", t):
        return 30
    return None


def extract_tickers(text, supported=None):
    """Return (supported tickers found in order, unsupported ticker-like words)."""
    supported = [s.upper() for s in (supported or DEFAULT_TICKERS)]
    found, unsupported = [], []
    # Company names
    for name, tick in COMPANY_ALIASES.items():
        if re.search(rf"\b{name}\b", text.lower()) and tick in supported and tick not in found:
            found.append((text.lower().find(name), tick))
    positions = {}
    for tick in supported:
        m = re.search(rf"(?<![A-Za-z]){tick}(?![A-Za-z])", text, flags=re.IGNORECASE)
        if m:
            positions[tick] = m.start()
    ordered = {t: p for p, t in found}
    ordered.update(positions)
    tickers = [t for t, _ in sorted(ordered.items(), key=lambda x: x[1])]
    # Unknown symbols: ALL-CAPS words of 2-5 letters that we do not recognise
    for word in re.findall(r"\b[A-Z]{2,5}\b", text):
        if word not in supported and word not in NOT_TICKERS and word not in unsupported:
            unsupported.append(word)
    return tickers, unsupported


def _has(text, words):
    return any(w in text for w in words)


def detect_intent(message, supported_tickers=None, last_ticker=None):
    """Analyse a message and return an Intent."""
    text = (message or "").strip()
    lower = f" {text.lower()} "
    supported = supported_tickers or DEFAULT_TICKERS
    tickers, unsupported = extract_tickers(text, supported)
    days = extract_days(text)
    words = re.findall(r"[a-z']+", lower)

    if not text:
        return Intent("HELP")

    # Greetings (only when the message is short and has no stock content)
    if len(words) <= 4 and words and words[0] in GREETINGS and not tickers:
        return Intent("GREETING")
    if _has(lower, HELP_WORDS) and not tickers:
        return Intent("HELP")

    is_compare = _has(lower, COMPARE_WORDS) and len(tickers) >= 2
    is_predict = _has(lower, PREDICT_WORDS)
    is_classify = _has(lower, CLASSIFY_WORDS)
    is_data = _has(lower, DATA_WORDS)
    is_concept = bool(re.match(r"\s*(what is|what's|what are|explain|define|meaning of|how does|how do|why)\b", lower.strip()))
    mentions_finance = _has(lower, FINANCE_WORDS) or bool(tickers)

    if is_compare:
        return Intent("COMPARE", tickers=tickers[:3], days=days)

    # "What is RSI?" style questions are general even if they contain data-ish words
    # ("Explain what stock market forecasting means" is a concept question, not a forecast
    #  request. A forecast request names a time span: "what is the forecast for next week?")
    asks_for_it = bool(last_ticker and re.search(r"\b(the|its|their)\s+(forecast|prediction|outlook)\b", lower))
    if is_concept and not tickers and not (is_predict and (days is not None or asks_for_it)):
        return Intent("GENERAL" if mentions_finance else "OFF_TOPIC")

    name = None
    if is_predict:
        name = "PREDICT"
    elif is_classify:
        name = "CLASSIFY"
    elif is_data or tickers:
        name = "DATA" if not (is_concept and not tickers) else "GENERAL"

    if name in ("PREDICT", "DATA", "CLASSIFY") or (name is None and tickers):
        used_context = False
        if not tickers and not unsupported:
            # Follow-up like "what about the next 10 days?" - reuse the last stock
            refers_back = bool(re.search(r"\b(it|this|that|the stock|same|again)\b", lower))
            if last_ticker and name and (name != "CLASSIFY" or refers_back):
                tickers, used_context = [last_ticker], True
            # CLASSIFY without a ticker ("rate all stocks") means: rank every stock
        if name == "PREDICT" and days is None:
            days = FORECAST_DAYS
        if days is not None:
            days = max(1, min(days, MAX_FORECAST_DAYS))
        return Intent(name or "DATA", tickers=tickers[:1] if name == "PREDICT" else tickers,
                      days=days, unsupported=unsupported if not tickers else [],
                      used_context=used_context)

    # Bare follow-ups such as "what about 10 days?" or "and TSLA?"
    if days is not None and last_ticker and len(words) <= 8:
        return Intent("PREDICT", tickers=[last_ticker], days=max(1, min(days, MAX_FORECAST_DAYS)),
                      used_context=True)

    return Intent("GENERAL" if mentions_finance else "OFF_TOPIC", unsupported=unsupported)
