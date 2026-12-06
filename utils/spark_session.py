"""Helper that creates (or reuses) the SparkSession used across the project."""

import os
import sys

# Make sure Spark workers use the same Python as this program (avoids version errors).
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import SPARK_DRIVER_MEMORY  # noqa: E402


def get_spark(app_name="FinancialAnalysisPlatform", driver_memory=None):
    """Create a local SparkSession with sensible, low-noise settings."""
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.driver.memory", driver_memory or SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ----------------------------------------------------------------------------
# Hadoop-free conversion helpers
#
# On Windows, Spark's own Parquet/model file writers need Hadoop's native
# "winutils" files. We avoid that completely: files are read/written with
# pandas, and data moves between pandas and Spark through plain Python lists.
# (Also works on every pandas / PySpark version, with no Arrow needed.)
# ----------------------------------------------------------------------------
def spark_to_pandas(df):
    """Collect a (small) Spark DataFrame into a pandas DataFrame."""
    import pandas as pd

    rows = df.collect()
    return pd.DataFrame([r.asDict() for r in rows], columns=df.columns)


def pandas_to_spark(spark, pdf):
    """
    Turn a pandas DataFrame into a Spark DataFrame.
    Column types: Ticker -> string, Date -> date, everything else -> double.
    """
    import pandas as pd
    from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType

    data = pdf.copy()
    fields = []
    for col in data.columns:
        if col == "Ticker":
            data[col] = data[col].astype(str)
            fields.append(StructField(col, StringType(), True))
        elif col == "Date":
            data[col] = pd.to_datetime(data[col]).dt.date
            fields.append(StructField(col, DateType(), True))
        else:
            data[col] = data[col].astype(float)
            fields.append(StructField(col, DoubleType(), True))
    rows = data.astype(object).values.tolist()
    return spark.createDataFrame(rows, StructType(fields))
