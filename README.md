# AI-Powered Financial Analysis Platform

A data-science project that collects stock data, engineers features with **PySpark**, stores them in
**SQLite**, forecasts prices with a **Spark MLlib Gradient Boosted Trees** model, rates stocks with a
**Random Forest**, and exposes everything through a **Streamlit chatbot ("FinSight AI")** and a 5-tab
**dashboard**. General questions are answered by **Llama 3.2 via Ollama**.

> Educational project. Forecasts are statistical estimates, not financial advice.

## Architecture
```
Yahoo Finance -> CSV -> PySpark (MA, RSI, volatility, returns, Sharpe) -> Parquet -> SQLite
                                   |                                          |
                          GBT forecaster (150 lag features)        Chatbot + Dashboard (Streamlit)
                          Random Forest (17 features)              Llama 3.2 for concept questions
```

## Quick start
See [SETUP.md](SETUP.md). Short version:
```bash
pip install -r requirements.txt && cp .env.example .env && python check_setup.py
python main.py --all          # or --sample for an offline demo with generated data
streamlit run chatbot/ai_prediction_chatbot.py --server.port 8502
streamlit run dashboard/dashboard_app.py --server.port 8501
```

## Project structure
```
main.py                           pipeline menu / --all / --sample
check_setup.py                    environment checker
config/config.py                  all settings (paths, tickers, hyper-parameters)
data_collection/stock_downloader.py   Yahoo Finance download + validation
data_collection/sample_data.py        offline synthetic data (clearly labelled demo)
preprocessing/spark_preprocessor.py   PySpark features -> data/processed_stocks.parquet
sql_interface/database_manager.py     SQLite (data/financial_data.db)
ml_models/spark_gbt_forecaster.py     Spark GBT forecaster
ml_models/investment_classifier.py    High/Medium/Low classifier
chatbot/intent_detector.py            rule-based intent + ticker/day extraction
chatbot/assistant.py                  chatbot logic (DB + models + Llama)
chatbot/charts.py                     Matplotlib -> base64 PNG charts
chatbot/ai_prediction_chatbot.py      Streamlit chatbot UI
dashboard/dashboard_app.py            Streamlit dashboard (5 tabs)
tests/test_pipeline.py                28 pytest tests
```

## Design decisions (good interview talking points)
1. **Chronological split (80/10/10 by date)** instead of random, so the model never sees the future.
2. **Scale-free features**: price lags are divided by yesterday's close, volume by its 30-day mean; the
   target is `Close / yesterday's Close`. One model serves all stocks and can predict new highs.
3. **Honest evaluation**: errors in dollars, compared with a naive "tomorrow = today" baseline, plus
   directional accuracy. Stock prices are close to a random walk, so beating the baseline is hard; the
   model card and chatbot say so when it does not.
4. **Iterative multi-day forecasts** with an uncertainty band that widens with the square root of the
   horizon, instead of adding fake random noise.
5. **Rolling Sharpe ratio** (30 days) so rows never use future data.
6. **Classifier honesty**: labels come from a transparent weighted score; the Random Forest learns to
   reproduce it and adds probabilities/feature importances.
7. **The LLM never supplies numbers**: prices, indicators and forecasts come from SQLite and the models;
   Llama only explains concepts, with a built-in glossary fallback if Ollama is offline.

## Chatbot examples
`Predict AAPL next 7 days` · `Show GOOGL latest data` · `Rate all stocks` · `Is MSFT a good investment?`
· `Compare AAPL and MSFT` · `What is RSI?` · follow-up: `what about 10 days?`

## Known limitations
- Predicted future days are fed back with Open=High=Low=Close, a simplification.
- Spark never writes files itself (works on Windows without winutils): Parquet is written with pandas and
  the trained GBT is stored as one Java-serialized file (`data/models/spark_gbt_forecaster.model`), so a
  model must be retrained after upgrading PySpark.
- Yahoo Finance is an unofficial source and can rate-limit or change format.
- Daily-data price forecasting has limited predictive power; use it to learn ML engineering, not to trade.
