"""
Main Pipeline Orchestrator - AI Financial Analysis Platform

USAGE
    python main.py            # interactive menu
    python main.py --all      # run the complete pipeline (steps 1-4), then exit
    python main.py --sample   # same, but with generated OFFLINE sample data (not real data)

MENU
    1. Data Collection (Yahoo Finance)      5. Run Chatbot  (http://localhost:8502)
    2. Preprocessing (PySpark)              6. Run Dashboard (http://localhost:8501)
    3. Database Setup (SQLite)              7. Run Complete Pipeline (1-4)
    4. Train ML Models (GBT + classifier)   8. Generate sample data (offline demo)
"""

import os
import subprocess
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import (  # noqa: E402
    BASE_DIR, CHATBOT_PORT, DASHBOARD_PORT, DISCLAIMER, get_logger, validate_config,
)

logger = get_logger("main")

MENU = """
============================================================
 AI-POWERED FINANCIAL ANALYSIS PLATFORM
============================================================
 1. Data Collection (Yahoo Finance)
 2. Preprocessing (PySpark)
 3. Database Setup (SQLite)
 4. Train ML Models (GBT forecaster + classifier)
 5. Run Chatbot
 6. Run Dashboard
 7. Run Complete Pipeline (steps 1-4)
 8. Generate SAMPLE data (offline demo, not real data)
 0. Exit
"""


def initialize_spark():
    """Create the Spark session used by preprocessing and training."""
    print("\nInitializing Spark session...")
    from utils.spark_session import get_spark
    return get_spark("FinancialPlatform")


def step_collect():
    from data_collection.stock_downloader import run_data_collection
    run_data_collection()


def step_sample():
    from data_collection.sample_data import generate_sample_data
    print("\nGenerating SYNTHETIC sample data (randomly generated, not real market data)...")
    generate_sample_data()


def step_preprocess(spark):
    from preprocessing.spark_preprocessor import run_preprocessing
    run_preprocessing(spark)


def step_database():
    from sql_interface.database_manager import run_database_setup
    run_database_setup()


def step_train(spark):
    from ml_models.investment_classifier import run_classifier_training
    from ml_models.spark_gbt_forecaster import run_model_training
    run_model_training(spark)
    run_classifier_training()


_SPARK = {"session": None}


def get_session():
    """Create the Spark session on first use and reuse it afterwards."""
    if _SPARK["session"] is None:
        _SPARK["session"] = initialize_spark()
    return _SPARK["session"]


def stop_spark():
    """Stop Spark (if running). Safe to call at any time, even if Spark already died."""
    session, _SPARK["session"] = _SPARK["session"], None
    if session is not None:
        try:
            session.stop()
        except Exception:
            pass


def run_streamlit(script, port):
    """
    Start a Streamlit app (Ctrl+C to stop it and return to the menu).

    Spark is stopped first: Ctrl+C is sent to ALL programs started from this terminal,
    so a running Spark session would be killed and could not be reused afterwards.
    """
    stop_spark()
    print(f"\nStarting {script} on http://localhost:{port}  (press Ctrl+C to stop)")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", script,
                        "--server.port", str(port)], cwd=BASE_DIR, check=False)
    except KeyboardInterrupt:
        print("\nStopped.")


def run_pipeline(sample=False):
    """Run steps 1-4 in order, stopping with a clear message if one fails."""
    steps = [
        ("Sample data" if sample else "Data collection", step_sample if sample else step_collect),
        ("Preprocessing", lambda: step_preprocess(get_session())),
        ("Database setup", step_database),
        ("Model training", lambda: step_train(get_session())),
    ]
    for name, func in steps:
        print(f"\n>>> {name}")
        try:
            func()
        except Exception as error:
            print(f"\n[FAILED] {name}: {error}")
            logger.debug("Details", exc_info=True)
            stop_spark()          # next attempt starts with a fresh Spark session
            return False
    print("\nPipeline finished. You can now run the chatbot (5) or dashboard (6).")
    return True


def main():
    problems = validate_config()
    if problems:
        print("Configuration problems:", problems)
        return

    args = sys.argv[1:]
    if "--all" in args or "--sample" in args:
        ok = run_pipeline(sample="--sample" in args)
        stop_spark()
        sys.exit(0 if ok else 1)

    print(DISCLAIMER)
    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()
        try:
            if choice == "1":
                step_collect()
            elif choice == "2":
                step_preprocess(get_session())
            elif choice == "3":
                step_database()
            elif choice == "4":
                step_train(get_session())
            elif choice == "5":
                run_streamlit("chatbot/ai_prediction_chatbot.py", CHATBOT_PORT)
            elif choice == "6":
                run_streamlit("dashboard/dashboard_app.py", DASHBOARD_PORT)
            elif choice == "7":
                run_pipeline()
            elif choice == "8":
                step_sample()
            elif choice == "0":
                break
            else:
                print("Please enter a number from the menu.")
        except Exception as error:
            print(f"\n[ERROR] {error}")
            logger.debug("Details", exc_info=True)
            stop_spark()          # a failed Spark step must not leave a broken session behind
    stop_spark()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
