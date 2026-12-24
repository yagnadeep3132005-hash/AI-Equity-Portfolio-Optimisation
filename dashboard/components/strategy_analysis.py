
"""Historical performance engine for strategy comparison."""

import numpy as np
import pandas as pd
import streamlit as st

from components.metrics import PROJECT_ROOT
from components.sources import read_all_strategy_allocations


PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"

TRADING_DAYS = 252


# Seven strategies used exclusively by Strategy Comparison.
STRATEGY_ORDER = [
    "Minimum Variance",
    "Maximum Sharpe",
    "HRP",
    "Genetic Algorithm",
    "Particle Swarm",
    "Diversified GA (30% cap)",
    "Diversified PSO (30% cap)",
]


@st.cache_data(show_spinner=False)
def load_comparison_returns():
    """Load and prepare the shared historical USD returns."""

    path = PROCESSED_DIR / "combined_returns_usd.pkl"

    if not path.exists():
        raise FileNotFoundError(
            f"Historical returns dataset not found: {path}"
        )

    returns = pd.read_pickle(path)

    if isinstance(returns, pd.Series):
        returns = returns.to_frame()

    returns = returns.copy()
    returns.index = pd.to_datetime(returns.index)

    returns = returns.apply(pd.to_numeric, errors="coerce")
    returns = returns.sort_index()

    # Use one common set of complete dates for every strategy.
    returns = returns.dropna(axis=0, how="any")

    if len(returns) < 60:
        raise ValueError(
            "Insufficient complete historical observations."
        )

    return returns


@st.cache_data(show_spinner=False)
def run_strategy_simulation():
    """
    Simulate all seven strategies using fixed portfolio weights.

    Returns:
        daily_returns: Historical daily returns by strategy.
        growth: Cumulative growth of one USD by strategy.
        metrics: Historical performance and risk metrics.
    """

    market_returns = load_comparison_returns()
    allocations = read_all_strategy_allocations()

    daily_results = {}

    for strategy in STRATEGY_ORDER:

        strategy_allocation = allocations[
            allocations["Strategy"] == strategy
        ].copy()

        if strategy_allocation.empty:
            raise ValueError(
                f"No allocation data found for {strategy}."
            )

        weights = (
            strategy_allocation
            .set_index("Ticker")["Allocation (%)"]
            / 100
        )

        missing_tickers = [
            ticker
            for ticker in weights.index
            if ticker not in market_returns.columns
        ]

        if missing_tickers:
            raise ValueError(
                f"Missing return data for {strategy}: "
                f"{missing_tickers}"
            )

        # Keep the same ticker order as the allocation weights.
        strategy_returns = market_returns[
            weights.index.tolist()
        ]

        weight_array = weights.to_numpy(dtype=float)

        # Daily portfolio return using fixed weights.
        portfolio_daily_return = (
            strategy_returns.to_numpy() @ weight_array
        )

        daily_results[strategy] = portfolio_daily_return

    daily_returns = pd.DataFrame(
        daily_results,
        index=market_returns.index,
    )

    # Cumulative growth of an initial investment of 1 USD.
    growth = (1 + daily_returns).cumprod()

    metrics = []

    for strategy in STRATEGY_ORDER:

        returns = daily_returns[strategy]

        annualised_return = (
            (1 + returns).prod()
            ** (TRADING_DAYS / len(returns))
            - 1
        )

        annualised_volatility = (
            returns.std() * np.sqrt(TRADING_DAYS)
        )

        # Include the initial investment value of 1.0.
        wealth = pd.concat([
            pd.Series(
                [1.0],
                index=[
                    returns.index[0] - pd.Timedelta(days=1)
                ],
            ),
            growth[strategy],
        ])

        running_peak = wealth.cummax()
        drawdown = wealth / running_peak - 1

        maximum_drawdown = drawdown.min()

        # Historical one-day VaR and CVaR at 95%.
        var_threshold = returns.quantile(0.05)

        historical_var = -var_threshold

        tail_returns = returns[
            returns <= var_threshold
        ]

        historical_cvar = -tail_returns.mean()

        metrics.append({
            "Strategy": strategy,
            "Historical Annualised Return": annualised_return,
            "Historical Annualised Volatility": annualised_volatility,
            "Maximum Drawdown": maximum_drawdown,
            "Historical Daily VaR (95%)": historical_var,
            "Historical Daily CVaR (95%)": historical_cvar,
            "Total Historical Return": growth[strategy].iloc[-1] - 1,
            "Observations": len(returns),
        })

    metrics = pd.DataFrame(metrics).set_index("Strategy")

    return daily_returns, growth, metrics
