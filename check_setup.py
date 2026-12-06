"""
check_setup.py - Verifies that your environment is ready for the project.

Run with:  python check_setup.py
"""

import importlib
import os
import re
import shutil
import subprocess
import sys

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def ok(m):
    print(f"  [OK]   {m}")


def fail(m):
    print(f"  [FAIL] {m}")


def warn(m):
    print(f"  [WARN] {m}")


def check_python():
    print("\n1. Python version")
    v = sys.version_info
    text = f"{v.major}.{v.minor}.{v.micro}"
    if (3, 10) <= (v.major, v.minor) <= (3, 14):
        ok(f"Python {text}")
        return True
    fail(f"Python {text}: please use Python 3.10 - 3.14")
    return False


def _pyspark_major():
    try:
        import pyspark
        return int(pyspark.__version__.split(".")[0])
    except Exception:
        return 0


def check_java():
    print("\n2. Java (needed by PySpark)")
    if shutil.which("java") is None:
        fail("Java not found. Install Java 17 or 21 (Temurin from adoptium.net) and reopen your terminal.")
        return False
    result = subprocess.run(["java", "-version"], capture_output=True, text=True)
    text = result.stderr or result.stdout
    line = next((l for l in text.splitlines() if "version" in l), "Java found")
    match = re.search(r'version "(\d+)(?:\.(\d+))?', line)
    major = 0
    if match:
        major = int(match.group(1))
        if major == 1 and match.group(2):      # old style: 1.8.0 -> Java 8
            major = int(match.group(2))
    if major and major < 17 and _pyspark_major() >= 4:
        fail(f"{line.strip()}  -> PySpark 4 needs Java 17 or newer")
        return False
    if major > 21:
        warn(f"{line.strip()}  (newer than 21: works in testing, but 17 or 21 is safest)")
    else:
        ok(line.strip())
    return True


def check_packages():
    print("\n3. Python packages")
    names = ["pyspark", "pandas", "numpy", "pyarrow", "yfinance", "requests", "sklearn",
             "joblib", "matplotlib", "plotly", "streamlit", "ollama", "dotenv", "pytest"]
    all_ok = True
    for name in names:
        try:
            module = importlib.import_module(name)
            ok(f"{name} {getattr(module, '__version__', '')}".strip())
        except ImportError:
            fail(f"{name} is not installed (run: pip install -r requirements.txt)")
            all_ok = False
    return all_ok


def check_spark():
    print("\n4. Starting a small Spark session (10-30 seconds)")
    print("     (Warnings about 'winutils' or 'native-hadoop' are harmless.)")
    try:
        from pyspark.sql import SparkSession
        spark = (SparkSession.builder.master("local[1]").appName("setup_check")
                 .config("spark.ui.enabled", "false").getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        count = spark.range(100).count()
        spark.stop()
        if count == 100:
            ok("Spark works")
            return True
        fail("Spark ran but returned a wrong result")
    except Exception as error:
        fail(f"Spark could not start: {error}")
    return False


def check_ollama():
    print("\n5. Ollama (optional - needed only for full Llama answers)")
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        if any(n.startswith("llama3.2") for n in names):
            ok("Ollama is running and llama3.2 is installed")
        else:
            warn("Ollama is running but llama3.2 is missing. Run: ollama pull llama3.2")
    except Exception:
        warn("Ollama is not running. The chatbot still works (built-in glossary mode).")


def main():
    print("=" * 60)
    print("PROJECT SETUP CHECK")
    print("=" * 60)
    py, java = check_python(), check_java()
    pkgs = check_packages()
    results = [py, java, pkgs]
    if pkgs and java:
        results.append(check_spark())
    check_ollama()
    print("\n" + "=" * 60)
    print("All required checks passed. Run: python main.py" if all(results)
          else "Some checks failed. Fix the [FAIL] items above, then run this again.")
    print("=" * 60)


if __name__ == "__main__":
    main()
