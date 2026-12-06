# Setup Guide

## 1. Requirements
- Python **3.10 to 3.14**
- Java **17 or 21** (needed by PySpark 4; Java 24 also worked in testing). Download Temurin from https://adoptium.net
- 8 GB RAM minimum (set `SPARK_DRIVER_MEMORY=2g` in `.env` if you have 8 GB)

## 2. Install
```bash
python -m venv venv                 # Windows: py -3.12 -m venv venv
source venv/bin/activate            # Windows PowerShell: venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env                # Windows: copy .env.example .env
python check_setup.py               # every required line should say [OK]
```
Java: `sudo apt install -y openjdk-17-jdk` (Ubuntu), `brew install openjdk@17` (macOS) or `winget install EclipseAdoptium.Temurin.17.JDK` (Windows).
If Spark says JAVA_HOME is not set: `export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64`.

## 3. Ollama + Llama 3.2 (optional, for full chatbot explanations)
The chatbot works without it (built-in glossary answers). Windows/Mac: install the app from https://ollama.com/download, then `ollama pull llama3.2`. Or with Docker:
```bash
docker run -d --name ollama -p 11434:11434 -v ollama_data:/root/.ollama --restart always ollama/ollama
docker exec -it ollama ollama pull llama3.2
curl http://localhost:11434/api/version
```
Restart later with `docker start ollama`.

## 4. Run the pipeline
```bash
python main.py --all       # real data from Yahoo Finance: collect -> Spark -> SQLite -> train
python main.py --sample    # OFFLINE demo with generated (fake) data
python main.py             # interactive menu
```
Then:
```bash
streamlit run chatbot/ai_prediction_chatbot.py --server.port 8502   # chatbot
streamlit run dashboard/dashboard_app.py --server.port 8501         # dashboard
pytest tests/test_pipeline.py -v                                     # tests
```

## Windows notes
- No `winutils.exe` / `HADOOP_HOME` setup is needed: the project never uses Spark's own file writers
  (Parquet is written with pandas, the model is saved as one file).
- Spark may still print `Did not find winutils.exe`, `native-hadoop`, or `incubator modules` warnings.
  They are harmless.
- When you press Ctrl+C to stop the chatbot/dashboard you may see `Terminate batch job (Y/N)?` or a
  long asyncio traceback. This is a Streamlit/Windows shutdown quirk and is harmless. Answer `Y`.
- Spark's temp folder cleanup sometimes prints `Exception while deleting Spark temp dir` on exit. Ignore it.

## Troubleshooting
| Problem | Fix |
|---|---|
| `Processed data ... is an empty folder` | A previous run crashed. Run menu option 2 again |
| Chatbot says "No data found yet" | The pipeline has not finished. Run `python main.py --all` (or `--sample`) |
| `[WinError 10061] ... actively refused it` in the menu | Spark's background process was closed. Restart `python main.py` |
| `ModuleNotFoundError` | The venv is not active, or run `pip install -r requirements.txt` |
| Yahoo returns no data / rate limit | Wait a minute and retry, `pip install -U yfinance`, or use `--sample` |
| Chatbot says Llama offline | Start Ollama (optional), then refresh the page |
| Port already in use | change `--server.port` |
