
"""Read-only access to files the notebooks already wrote."""

from pathlib import Path

import pandas as pd
import streamlit as st

from components.metrics import PROJECT_ROOT


RESULTS = PROJECT_ROOT / "results"
PROCESSED = PROJECT_ROOT / "datasets" / "processed"


# ============================================================
# PUBLISHED STRATEGY COMPARISON
# ============================================================

@st.cache_data(show_spinner=False)
def read_comparison() -> pd.DataFrame:
    """Reconciled strategy table from notebook 08. Metrics are the index."""

    frame = pd.read_csv(
        RESULTS / "final_portfolio_comparison.csv"
    )

    label = frame.columns[0]

    return frame.rename(
        columns={label: "Metric"}
    ).set_index("Metric")


# ============================================================
# DATASET READERS
# ============================================================

@st.cache_data(show_spinner=False)
def read_prices() -> pd.DataFrame:
    frame = pd.read_csv(
        PROCESSED / "combined_prices_usd.csv",
        parse_dates=["Date"]
    )

    return frame.sort_values("Date")


@st.cache_data(show_spinner=False)
def read_asset_stats() -> pd.DataFrame:
    """Annual return and volatility saved with the clustering results."""

    return pd.read_csv(
        RESULTS / "kmeans_clustering_results.csv"
    )


@st.cache_data(show_spinner=False)
def read_supervised_metrics() -> pd.DataFrame:
    return pd.read_csv(
        RESULTS / "supervised_model_comparison.csv"
    )


# ============================================================
# FILE PATH HELPER
# ============================================================

def published_file(name: str) -> Path:
    """Return the path of a file inside the results directory."""

    return RESULTS / name


# ============================================================
# STRATEGY ALLOCATION READER
# ============================================================

@st.cache_data(show_spinner=False)
def read_all_strategy_allocations() -> pd.DataFrame:
    """
    Load and standardise allocation percentages for seven strategies.

    The original five strategies retain their existing allocation files.

    Two diversified experimental strategies are added from the
    GA and PSO experiment allocation files.

    This function is used by Strategy Comparison.
    """

    # --------------------------------------------------------
    # ORIGINAL FIVE STRATEGIES
    # --------------------------------------------------------

    files = {
        "Minimum Variance": "minimum_variance_allocation.csv",
        "Maximum Sharpe": "combined_max_sharpe_allocation.csv",
        "HRP": "hrp_allocation.csv",
        "Genetic Algorithm": "ga_allocation.csv",
        "Particle Swarm": "pso_allocation.csv",
    }

    allocations = []

    for strategy, filename in files.items():

        path = published_file(filename)

        if not path.exists():
            raise FileNotFoundError(
                f"Allocation file not found: {path}"
            )

        frame = pd.read_csv(path)

        if "Ticker" not in frame.columns:
            raise ValueError(
                f"{filename} must contain a Ticker column."
            )

        if "Weight" in frame.columns:

            frame["Allocation (%)"] = (
                pd.to_numeric(
                    frame["Weight"],
                    errors="coerce"
                ) * 100
            )

        elif "Allocation (%)" in frame.columns:

            frame["Allocation (%)"] = pd.to_numeric(
                frame["Allocation (%)"],
                errors="coerce"
            )

        else:
            raise ValueError(
                f"{filename} must contain either "
                "'Weight' or 'Allocation (%)'."
            )

        frame = frame[
            ["Ticker", "Allocation (%)"]
        ].copy()

        frame["Strategy"] = strategy

        allocations.append(frame)

    # --------------------------------------------------------
    # TWO DIVERSIFIED EXPERIMENTAL STRATEGIES
    # --------------------------------------------------------

    experimental_files = {
        "ga_experiment_allocations.csv": {
            "Diversified GA": "Diversified GA (30% cap)"
        },

        "pso_experiment_allocations.csv": {
            "Diversified PSO": "Diversified PSO (30% cap)"
        },
    }

    for filename, strategy_columns in experimental_files.items():

        path = published_file(filename)

        if not path.exists():
            raise FileNotFoundError(
                f"Experimental allocation file not found: {path}"
            )

        frame = pd.read_csv(path)

        # The first column contains ticker symbols.
        ticker_column = frame.columns[0]

        for source_column, strategy_name in strategy_columns.items():

            if source_column not in frame.columns:
                raise ValueError(
                    f"Column '{source_column}' not found in {filename}."
                )

            strategy_frame = frame[
                [ticker_column, source_column]
            ].copy()

            strategy_frame.columns = [
                "Ticker",
                "Allocation (%)"
            ]

            # Experimental CSV values are decimal weights.
            # Example: 0.30 becomes 30%.
            strategy_frame["Allocation (%)"] = (
                pd.to_numeric(
                    strategy_frame["Allocation (%)"],
                    errors="coerce"
                ) * 100
            )

            strategy_frame["Strategy"] = strategy_name

            allocations.append(strategy_frame)

    # --------------------------------------------------------
    # COMBINE ALL SEVEN STRATEGIES
    # --------------------------------------------------------

    combined = pd.concat(
        allocations,
        ignore_index=True
    )

    combined["Ticker"] = combined["Ticker"].astype(str)

    combined["Allocation (%)"] = pd.to_numeric(
        combined["Allocation (%)"],
        errors="coerce"
    )

    combined = combined.dropna(
        subset=["Ticker", "Allocation (%)"]
    )

    combined = combined[
        [
            "Ticker",
            "Allocation (%)",
            "Strategy"
        ]
    ]

    return combined
