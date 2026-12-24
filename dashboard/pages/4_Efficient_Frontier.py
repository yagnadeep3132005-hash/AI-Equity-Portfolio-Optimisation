
"""Efficient frontier and portfolio optimisation research page."""

from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scipy.optimize import minimize

from components.layout import mount_page, section
from components.sources import read_asset_stats
from components.metrics import PROJECT_ROOT
from components.theme import (
    FONT,
    INK,
    MUTED,
    HAIRLINE,
    GOLD,
    SERIES,
)


# ============================================================
# CONFIGURATION
# ============================================================

TRADING_DAYS = 252

# Risk-free rate used in the project's published comparison.
# Notebook 08 reports approximately 4.0552%.
RISK_FREE_RATE = 0.040552

RESULTS_DIR = PROJECT_ROOT / "results"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"

CHART_CONFIG = {
    "displayModeBar": False,
    "displaylogo": False,
}


# ============================================================
# PAGE HEADER
# ============================================================

mount_page(
    document_title="Frontier · Equity desk",
    eyebrow="Portfolio · Mean-variance optimisation",
    title="Efficient frontier",
    lede=(
        "Explore the relationship between portfolio risk and expected "
        "return. Compare simulated portfolios with minimum-variance "
        "and maximum-Sharpe solutions."
    ),
    heading_icon=(
        Path(__file__).resolve().parents[1]
        / "assets"
        / "frontier_icon.svg"
    ),
)


# ============================================================
# LOAD HISTORICAL RETURNS
# ============================================================

@st.cache_data(show_spinner=False)
def load_returns():

    path = PROCESSED_DIR / "combined_returns_usd.pkl"

    if not path.exists():
        raise FileNotFoundError(
            f"Combined returns dataset not found: {path}"
        )

    returns = pd.read_pickle(path)

    if isinstance(returns, pd.Series):
        returns = returns.to_frame()

    returns = returns.copy()

    returns.index = pd.to_datetime(returns.index)

    returns = returns.apply(
        pd.to_numeric,
        errors="coerce",
    )

    returns = returns.sort_index()

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    returns = returns.dropna(axis=0, how="any")

    if len(returns) < 60:
        raise ValueError(
            "Insufficient historical observations for optimisation."
        )

    return returns


try:

    returns = load_returns()

except Exception as error:

    st.error(f"Unable to load historical returns: {error}")
    st.stop()


# ============================================================
# ASSET SELECTION
# ============================================================

section(
    "Portfolio configuration",
    "Choose the equities included in the mean-variance analysis."
)

available_assets = returns.columns.tolist()

selected_assets = st.multiselect(
    "Select portfolio assets",
    options=available_assets,
    default=available_assets,
    help="Select at least two assets for portfolio optimisation.",
)

if len(selected_assets) < 2:

    st.warning(
        "Select at least two assets to calculate an efficient frontier."
    )

    st.stop()


asset_returns = returns[selected_assets].copy()

annual_returns = asset_returns.mean() * TRADING_DAYS

annual_covariance = asset_returns.cov() * TRADING_DAYS

asset_count = len(selected_assets)


# ============================================================
# PORTFOLIO MATHEMATICS
# ============================================================

def portfolio_return(weights):

    return float(
        np.dot(weights, annual_returns.values)
    )


def portfolio_volatility(weights):

    variance = float(
        np.dot(
            weights.T,
            np.dot(annual_covariance.values, weights),
        )
    )

    return float(np.sqrt(max(variance, 0)))


def portfolio_sharpe(weights):

    risk = portfolio_volatility(weights)

    if risk <= 1e-12:
        return np.nan

    return (
        portfolio_return(weights) - RISK_FREE_RATE
    ) / risk


bounds = tuple(
    (0.0, 1.0)
    for _ in range(asset_count)
)

initial_weights = np.repeat(
    1 / asset_count,
    asset_count,
)

weight_constraint = {
    "type": "eq",
    "fun": lambda weights: np.sum(weights) - 1,
}


# ============================================================
# MINIMUM VARIANCE OPTIMISATION
# ============================================================

minimum_variance_result = minimize(
    lambda weights: portfolio_volatility(weights) ** 2,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=[weight_constraint],
    options={
        "maxiter": 1000,
        "ftol": 1e-12,
    },
)

if not minimum_variance_result.success:

    st.error(
        "Minimum Variance optimisation failed: "
        + minimum_variance_result.message
    )

    st.stop()


minimum_variance_weights = minimum_variance_result.x

minimum_variance_return = portfolio_return(
    minimum_variance_weights
)

minimum_variance_volatility = portfolio_volatility(
    minimum_variance_weights
)


# ============================================================
# MAXIMUM SHARPE OPTIMISATION
# ============================================================

def negative_sharpe(weights):

    sharpe = portfolio_sharpe(weights)

    if not np.isfinite(sharpe):
        return 1e6

    return -sharpe


maximum_sharpe_result = minimize(
    negative_sharpe,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=[weight_constraint],
    options={
        "maxiter": 1000,
        "ftol": 1e-12,
    },
)

if not maximum_sharpe_result.success:

    st.error(
        "Maximum Sharpe optimisation failed: "
        + maximum_sharpe_result.message
    )

    st.stop()


maximum_sharpe_weights = maximum_sharpe_result.x

maximum_sharpe_return = portfolio_return(
    maximum_sharpe_weights
)

maximum_sharpe_volatility = portfolio_volatility(
    maximum_sharpe_weights
)

maximum_sharpe_ratio = portfolio_sharpe(
    maximum_sharpe_weights
)


# ============================================================
# SIMULATED PORTFOLIOS
# ============================================================

@st.cache_data(show_spinner=False)
def generate_random_portfolios(
    expected_returns,
    covariance,
    count=5000,
    seed=42,
):

    rng = np.random.default_rng(seed)

    number_assets = len(expected_returns)

    weights = rng.dirichlet(
        np.ones(number_assets),
        size=count,
    )

    portfolio_returns = weights @ expected_returns

    portfolio_variances = np.einsum(
        "ij,jk,ik->i",
        weights,
        covariance,
        weights,
    )

    portfolio_volatilities = np.sqrt(
        np.maximum(portfolio_variances, 0)
    )

    sharpe_ratios = (
        portfolio_returns - RISK_FREE_RATE
    ) / np.maximum(portfolio_volatilities, 1e-12)

    return pd.DataFrame({
        "Return": portfolio_returns,
        "Volatility": portfolio_volatilities,
        "Sharpe": sharpe_ratios,
    })


simulation = generate_random_portfolios(
    annual_returns.values,
    annual_covariance.values,
)


# ============================================================
# EFFICIENT FRONTIER CALCULATION
# ============================================================

@st.cache_data(show_spinner=False)
def calculate_frontier(
    expected_returns,
    covariance,
    number_points=45,
):

    expected_returns = np.asarray(
        expected_returns,
        dtype=float,
    )

    covariance = np.asarray(
        covariance,
        dtype=float,
    )

    n_assets = len(expected_returns)

    min_return = float(np.min(expected_returns))
    max_return = float(np.max(expected_returns))

    targets = np.linspace(
        min_return,
        max_return,
        number_points,
    )

    initial = np.repeat(
        1 / n_assets,
        n_assets,
    )

    bounds = tuple(
        (0.0, 1.0)
        for _ in range(n_assets)
    )

    frontier_points = []

    for target in targets:

        constraints = [
            {
                "type": "eq",
                "fun": lambda weights: np.sum(weights) - 1,
            },
            {
                "type": "eq",
                "fun": lambda weights, target=target: (
                    np.dot(weights, expected_returns) - target
                ),
            },
        ]

        result = minimize(
            lambda weights: float(
                weights.T @ covariance @ weights
            ),
            initial,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": 1000,
                "ftol": 1e-10,
            },
        )

        if result.success:

            volatility = np.sqrt(
                max(
                    float(
                        result.x.T @ covariance @ result.x
                    ),
                    0,
                )
            )

            actual_return = float(
                np.dot(result.x, expected_returns)
            )

            frontier_points.append({
                "Return": actual_return,
                "Volatility": volatility,
            })

    return pd.DataFrame(frontier_points)


frontier = calculate_frontier(
    annual_returns.values,
    annual_covariance.values,
)


# ============================================================
# OPTIMISATION SNAPSHOT
# ============================================================

section("Optimisation snapshot")

metric1, metric2, metric3, metric4 = st.columns(
    4,
    gap="medium",
)

with metric1:

    st.metric(
        "Minimum variance risk",
        f"{minimum_variance_volatility:.2%}",
    )

with metric2:

    st.metric(
        "Minimum variance return",
        f"{minimum_variance_return:.2%}",
    )

with metric3:

    st.metric(
        "Maximum Sharpe return",
        f"{maximum_sharpe_return:.2%}",
    )

with metric4:

    st.metric(
        "Maximum Sharpe ratio",
        f"{maximum_sharpe_ratio:.3f}",
    )


# ============================================================
# EFFICIENT FRONTIER CHART
# ============================================================

section(
    "Efficient frontier",
    "Each point represents a feasible long-only portfolio. "
    "The frontier traces the lowest achievable risk at each "
    "target expected return."
)

frontier_fig = go.Figure()

# Simulated portfolios.
frontier_fig.add_trace(
    go.Scatter(
        x=simulation["Volatility"],
        y=simulation["Return"],
        mode="markers",
        name="Simulated portfolios",
        marker={
            "size": 4,
            "color": simulation["Sharpe"],
            "colorscale":"Viridis",
            "showscale": True,
            "colorbar": {
                "title": "Sharpe",
                "thickness": 12,
            },
            "opacity": 0.45,
        },
        hovertemplate=(
            "Return: %{y:.2%}<br>"
            "Risk: %{x:.2%}<br>"
            "Sharpe: %{marker.color:.3f}"
            "<extra></extra>"
        ),
    )
)

# Efficient frontier curve.
if not frontier.empty:

    frontier_fig.add_trace(
        go.Scatter(
            x=frontier["Volatility"],
            y=frontier["Return"],
            mode="lines",
            name="Efficient frontier",
            line={
                "color": GOLD,
                "width": 4,
            },
            hovertemplate=(
                "Expected return: %{y:.2%}<br>"
                "Portfolio risk: %{x:.2%}"
                "<extra></extra>"
            ),
        )
    )


# Individual assets.
asset_volatilities = np.sqrt(
    np.diag(annual_covariance.values)
)

frontier_fig.add_trace(
    go.Scatter(
        x=asset_volatilities,
        y=annual_returns.values,
        mode="markers+text",
        name="Individual equities",
        text=selected_assets,
        textposition="top center",
        textfont={
            "size": 10,
            "color": INK,
        },
        marker={
            "size": 10,
            "color": "#38BDF8",
            "symbol": "diamond",
            "line": {
                "color": "#E0F2FE",
                "width": 1,
            },
        },
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Annual return: %{y:.2%}<br>"
            "Annual volatility: %{x:.2%}"
            "<extra></extra>"
        ),
    )
)


# Minimum variance portfolio.
frontier_fig.add_trace(
    go.Scatter(
        x=[minimum_variance_volatility],
        y=[minimum_variance_return],
        mode="markers",
        name="Minimum Variance",
        marker={
            "size": 16,
            "color": "#22C55E",
            "symbol": "star",
            "line": {
                "color": "#FFFFFF",
                "width": 1,
            },
        },
        hovertemplate=(
            "<b>Minimum Variance</b><br>"
            "Return: %{y:.2%}<br>"
            "Risk: %{x:.2%}"
            "<extra></extra>"
        ),
    )
)


# Maximum Sharpe portfolio.
frontier_fig.add_trace(
    go.Scatter(
        x=[maximum_sharpe_volatility],
        y=[maximum_sharpe_return],
        mode="markers",
        name="Maximum Sharpe",
        marker={
            "size": 16,
            "color": "#F97316",
            "symbol": "star",
            "line": {
                "color": "#FFFFFF",
                "width": 1,
            },
        },
        hovertemplate=(
            "<b>Maximum Sharpe</b><br>"
            "Return: %{y:.2%}<br>"
            "Risk: %{x:.2%}<br>"
            "Sharpe: %{customdata:.3f}"
            "<extra></extra>"
        ),
        customdata=[maximum_sharpe_ratio],
    )
)


frontier_fig.update_layout(
    title={
        "text": "Risk-return opportunity set",
        "x": 0.01,
    },
    xaxis_title="Annualised portfolio volatility",
    yaxis_title="Expected annual return",
    hovermode="closest",
    legend={
        "orientation": "h",
        "y": 1.12,
        "x": 0,
    },
)

frontier_fig.update_xaxes(
    tickformat=".1%",
    showgrid=True,
    gridcolor=HAIRLINE,
)

frontier_fig.update_yaxes(
    tickformat=".1%",
    showgrid=True,
    gridcolor=HAIRLINE,
)

st.plotly_chart(
    frontier_fig,
    width="stretch",
    config=CHART_CONFIG,
)

st.caption(
    "Simulated portfolios use random long-only weights. "
    "The efficient frontier is calculated using long-only "
    "mean-variance optimisation. Results use historical "
    "annualised mean returns and covariance."
)




# ============================================================
# TARGET RETURN ANALYSIS
# ============================================================

section(
    "Target-return portfolio",
    "Explore the minimum-risk portfolio for a selected expected annual return."
)

# ------------------------------------------------------------
# TARGET RETURN RANGE
# ------------------------------------------------------------

minimum_target = float(
    min(minimum_variance_return, maximum_sharpe_return)
)

maximum_target = float(
    max(annual_returns.max(), maximum_sharpe_return)
)

# ------------------------------------------------------------
# TARGET RETURN SLIDER
# ------------------------------------------------------------

target_return = st.slider(
    "Target expected annual return",
    min_value=float(minimum_target),
    max_value=float(maximum_target),
    value=float(
        min(
            max(
                maximum_sharpe_return,
                minimum_target,
            ),
            maximum_target,
        )
    ),
    step=0.0025,
    format="%.2f",
)



# ------------------------------------------------------------
# SELECTED TARGET RETURN CARD
# ------------------------------------------------------------

target_card_html = f"""
<div style="
    background: linear-gradient(
        110deg,
        rgba(14, 165, 233, 0.13),
        rgba(20, 184, 166, 0.10)
    );
    border: 1px solid rgba(45, 212, 191, 0.30);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 4px 0 14px 0;
">
    <div style="
        color: #94A3B8;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
    ">
        Selected target return
    </div>

    <div style="
        color: #5EEAD4;
        font-size: 30px;
        font-weight: 700;
        margin-top: 5px;
        font-family: monospace;
    ">
        {target_return:.2%}
    </div>

    <div style="
        color: #94A3B8;
        font-size: 12px;
        margin-top: 3px;
    ">
        Expected annual portfolio return
    </div>
</div>
"""

st.html(target_card_html)



# ------------------------------------------------------------
# TARGET PORTFOLIO OPTIMISATION
# ------------------------------------------------------------

target_constraints = [
    weight_constraint,
    {
        "type": "eq",
        "fun": lambda weights: (
            portfolio_return(weights) - target_return
        ),
    },
]

target_result = minimize(
    lambda weights: portfolio_volatility(weights) ** 2,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=target_constraints,
    options={
        "maxiter": 1000,
        "ftol": 1e-10,
    },
)

# ------------------------------------------------------------
# TARGET PORTFOLIO RESULTS
# ------------------------------------------------------------

if target_result.success:

    target_weights = target_result.x

    target_risk = portfolio_volatility(
        target_weights
    )

    target_actual_return = portfolio_return(
        target_weights
    )

    target_sharpe = portfolio_sharpe(
        target_weights
    )

    t1, t2, t3 = st.columns(
        3,
        gap="medium",
    )

    with t1:

        st.metric(
            "Achieved annual return",
            f"{target_actual_return:.2%}",
        )

    with t2:

        st.metric(
            "Annual portfolio risk",
            f"{target_risk:.2%}",
        )

    with t3:

        st.metric(
            "Portfolio Sharpe ratio",
            (
                f"{target_sharpe:.3f}"
                if np.isfinite(target_sharpe)
                else "N/A"
            ),
        )

else:

    st.warning(
        "The optimiser could not find a feasible portfolio "
        "for this target return. Try another target."
    )

    target_weights = None




# ============================================================
# PORTFOLIO WEIGHT COMPARISON
# ============================================================

section("Optimised portfolio allocations")

allocation_data = pd.DataFrame({
    "Ticker": selected_assets,
    "Minimum Variance (%)": minimum_variance_weights * 100,
    "Maximum Sharpe (%)": maximum_sharpe_weights * 100,
})

if target_weights is not None:

    allocation_data["Target Return Portfolio (%)"] = (
        target_weights * 100
    )


st.dataframe(
    allocation_data,
    width="stretch",
    hide_index=True,
    column_config={
        "Ticker": st.column_config.TextColumn(
            "Equity"
        ),
        "Minimum Variance (%)": st.column_config.NumberColumn(
            "Minimum variance",
            format="%.2f%%",
        ),
        "Maximum Sharpe (%)": st.column_config.NumberColumn(
            "Maximum Sharpe",
            format="%.2f%%",
        ),
        "Target Return Portfolio (%)": st.column_config.NumberColumn(
            "Target return portfolio",
            format="%.2f%%",
        ),
    },
)


# ============================================================
# METHODOLOGY
# ============================================================

with st.expander("Understanding the efficient frontier"):

    st.markdown(
        """
        **Expected annual return**

        Historical mean daily asset returns multiplied by 252.

        **Annualised covariance**

        Daily return covariance multiplied by 252. This measures
        how asset returns vary together.

        **Portfolio risk**

        Calculated as the square root of the portfolio variance:

        `sqrt(w.T @ covariance @ w)`

        **Minimum Variance portfolio**

        Finds the long-only asset weights that minimise
        portfolio variance, subject to weights summing to 100%.

        **Maximum Sharpe portfolio**

        Finds the long-only portfolio with the highest excess
        return per unit of annualised volatility.

        **Efficient frontier**

        Each point represents the minimum achievable volatility
        for a particular target expected return.

        **Risk-free rate**

        The Sharpe optimisation uses the project's published
        US risk-free rate assumption of 4.0552%.

        These calculations are historical estimates and are
        not guarantees of future portfolio performance.
        """
    )
