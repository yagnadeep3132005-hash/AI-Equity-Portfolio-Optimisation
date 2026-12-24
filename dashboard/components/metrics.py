
from pathlib import Path
import pandas as pd
import streamlit as st

# Locate the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Results folder
RESULTS_DIR = PROJECT_ROOT / "results"


def load_csv(filename):
    """
    Load a CSV file from the project's results folder.
    """
    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        st.error(f"File not found: {filename}")
        return None

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        st.error(f"Could not load {filename}: {error}")
        return None


def load_allocation(filename):
    """
    Load portfolio allocations and standardise column names.
    """
    df = load_csv(filename)

    if df is None:
        return None

    df.columns = df.columns.str.strip()

    # Standardise different allocation column names
    if "Allocation (%)" in df.columns:
        df = df.rename(columns={"Allocation (%)": "Weight"})
        df["Weight"] = df["Weight"] / 100

    if "Ticker" not in df.columns or "Weight" not in df.columns:
        st.error(f"Unexpected allocation format in {filename}")
        return None

    # Remove tiny numerical values
    df["Weight"] = df["Weight"].where(df["Weight"].abs() > 1e-10, 0)

    return df


def load_performance(filename):
    """
    Load portfolio performance metrics.
    """
    df = load_csv(filename)

    if df is None:
        return None

    if not {"Metric", "Value"}.issubset(df.columns):
        st.error(f"Unexpected performance format in {filename}")
        return None

    return df


def get_metric(performance_df, metric_name):
    """
    Retrieve one performance metric by its name.
    """
    if performance_df is None:
        return None

    result = performance_df.loc[
        performance_df["Metric"] == metric_name,
        "Value"
    ]

    if result.empty:
        return None

    return float(result.iloc[0])
