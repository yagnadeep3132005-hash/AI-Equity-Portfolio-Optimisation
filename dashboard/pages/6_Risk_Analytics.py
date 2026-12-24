
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from pathlib import Path

from components.layout import mount_page, section


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "datasets" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"

TRADING_DAYS = 252
CONFIDENCE_LEVEL = 0.95
ROLLING_WINDOW = 30

STRATEGIES = {
    "Minimum Variance": {
        "allocation": "minimum_variance_allocation.csv",
    },
    "Maximum Sharpe": {
        "allocation": "combined_max_sharpe_allocation.csv",
    },
    "Hierarchical Risk Parity": {
        "allocation": "hrp_allocation.csv",
    },
    "Genetic Algorithm": {
        "allocation": "ga_allocation.csv",
    },
    "Particle Swarm": {
        "allocation": "pso_allocation.csv",
    },
}

CHART_CONFIG = {
    "displayModeBar": False,
    "displaylogo": False,
}

COLORS = {
    "blue": "#3B82F6",
    "green": "#22C55E",
    "red": "#EF4444",
    "yellow": "#FACC15",
    "purple": "#A855F7",
    "cyan": "#06B6D4",
}


# ============================================================
# PAGE HEADER
# ============================================================

mount_page(
    document_title="Risk · Equity desk",
    eyebrow="Research · Historical risk",
    title="Portfolio risk analytics",
    lede=(
        "Historical portfolio risk, downside exposure, "
        "drawdown, and stock-level risk contribution "
        "across optimisation strategies."
    ),
    heading_icon=(
        Path(__file__).resolve().parents[1]
        / "assets"
        / "risk_icon.svg"
    ),
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_daily_returns():

    path = DATA_DIR / "combined_returns_usd.pkl"

    if not path.exists():
        raise FileNotFoundError(
            f"Daily returns dataset not found: {path}"
        )

    data = pd.read_pickle(path)

    if isinstance(data, pd.Series):
        data = data.to_frame()

    data = data.copy()
    data.index = pd.to_datetime(data.index)

    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.sort_index()

    return data


@st.cache_data
def load_allocation(filename):

    path = RESULTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Allocation file not found: {path}"
        )

    allocation = pd.read_csv(path)

    if "Ticker" not in allocation.columns:
        raise ValueError(
            f"{filename} must contain a Ticker column."
        )

    if "Allocation (%)" in allocation.columns:

        allocation["Weight"] = (
            pd.to_numeric(
                allocation["Allocation (%)"],
                errors="coerce"
            ) / 100
        )

    elif "Weight" in allocation.columns:

        allocation["Weight"] = pd.to_numeric(
            allocation["Weight"],
            errors="coerce"
        )

    else:
        raise ValueError(
            f"{filename} must contain Weight or Allocation (%)."
        )

    allocation = allocation.dropna(
        subset=["Ticker", "Weight"]
    )

    allocation["Ticker"] = allocation["Ticker"].astype(str)

    allocation["Weight"] = allocation["Weight"].clip(lower=0)

    allocation.loc[
        allocation["Weight"].abs() < 1e-10,
        "Weight"
    ] = 0

    total_weight = allocation["Weight"].sum()

    if total_weight <= 0:
        raise ValueError(
            f"{filename} has no positive portfolio weights."
        )

    # Normalise rounding differences.
    allocation["Weight"] = (
        allocation["Weight"] / total_weight
    )

    allocation = (
        allocation.groupby("Ticker", as_index=False)["Weight"]
        .sum()
    )

    allocation["Weight"] = (
        allocation["Weight"] / allocation["Weight"].sum()
    )

    return allocation


# ============================================================
# CHART THEME
# ============================================================

def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#E5E7EB",
            family="Arial",
            size=12
        ),
        margin=dict(l=45, r=25, t=35, b=45),
        hoverlabel=dict(
            bgcolor="#111827",
            font_color="#FFFFFF"
        ),
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=False,
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=False,
    )

    return fig


def show_chart(fig, height=400):

    st.plotly_chart(
        style_chart(fig, height),
        width="stretch",
        config=CHART_CONFIG,
    )


# ============================================================
# LOAD HISTORICAL DATA
# ============================================================

try:

    daily_returns = load_daily_returns()

except Exception as error:

    st.error(f"Unable to load historical returns: {error}")
    st.stop()


# ============================================================
# PORTFOLIO SELECTION
# ============================================================

section("Portfolio configuration")

config_col1, config_col2 = st.columns(
    [1, 1],
    gap="large"
)

with config_col1:

    selected_strategy = st.selectbox(
        "Select optimisation strategy",
        list(STRATEGIES.keys()),
    )

with config_col2:

    total_investment = st.number_input(
        "Investment amount (USD)",
        min_value=100.0,
        value=10000.0,
        step=500.0,
        format="%.2f",
    )


try:

    allocation = load_allocation(
        STRATEGIES[selected_strategy]["allocation"]
    )

except Exception as error:

    st.error(f"Unable to load portfolio allocation: {error}")
    st.stop()


# ============================================================
# ALIGN WEIGHTS WITH HISTORICAL RETURNS
# ============================================================

weights = (
    allocation.set_index("Ticker")["Weight"]
)

missing_tickers = [
    ticker for ticker in weights.index
    if ticker not in daily_returns.columns
]

if missing_tickers:

    st.error(
        "The following portfolio stocks are missing "
        f"from daily_returns.pkl: {missing_tickers}"
    )

    st.stop()


# Keep only portfolio stocks in weight order.
portfolio_returns = daily_returns[
    weights.index.tolist()
].copy()


# Use dates where every portfolio stock has a valid return.
portfolio_returns = portfolio_returns.dropna(
    axis=0,
    how="any"
)

if len(portfolio_returns) < 60:

    st.error(
        "Insufficient complete historical observations "
        "to calculate portfolio risk reliably."
    )

    st.stop()


weight_array = weights.reindex(
    portfolio_returns.columns
).to_numpy(dtype=float)


# Historical daily portfolio return.
daily_portfolio_returns = (
    portfolio_returns.to_numpy() @ weight_array
)

portfolio_returns_series = pd.Series(
    daily_portfolio_returns,
    index=portfolio_returns.index,
    name="Portfolio Return",
)


# ============================================================
# CORE RISK CALCULATIONS
# ============================================================

daily_volatility = portfolio_returns_series.std()

annual_volatility = (
    daily_volatility * np.sqrt(TRADING_DAYS)
)

annual_return = (
    (1 + portfolio_returns_series).prod()
    ** (TRADING_DAYS / len(portfolio_returns_series))
    - 1
)


# Historical one-day VaR at 95% confidence.
var_threshold = portfolio_returns_series.quantile(
    1 - CONFIDENCE_LEVEL
)

var_daily = -var_threshold


# Historical one-day CVaR.
tail_returns = portfolio_returns_series[
    portfolio_returns_series <= var_threshold
]

cvar_daily = -tail_returns.mean()


# Dollar loss estimates.
var_usd = var_daily * total_investment

cvar_usd = cvar_daily * total_investment


# ============================================================
# PORTFOLIO PROFITABILITY CALCULATIONS
# ============================================================

# Cumulative portfolio growth.
portfolio_growth = (
    1 + portfolio_returns_series
).cumprod()


# Total historical return.
total_return = portfolio_growth.iloc[-1] - 1


# Historical ending portfolio value.
ending_portfolio_value = (
    total_investment * portfolio_growth.iloc[-1]
)


# Total historical profit or loss.
total_profit_loss = (
    ending_portfolio_value - total_investment
)


# Annualised historical return.
annualised_profitability = annual_return


# Include initial investment as the starting portfolio value.
initial_date = (
    portfolio_returns_series.index[0]
    - pd.Timedelta(days=1)
)

portfolio_value = pd.concat([
    pd.Series(
        [total_investment],
        index=[initial_date],
        name="Portfolio Value",
    ),
    total_investment * portfolio_growth,
])


# Drawdown from initial investment and subsequent peaks.
running_peak = portfolio_value.cummax()

drawdown = (
    portfolio_value / running_peak
) - 1

maximum_drawdown = drawdown.min()


# Rolling annualised volatility.
rolling_volatility = (
    portfolio_returns_series
    .rolling(ROLLING_WINDOW)
    .std()
    * np.sqrt(TRADING_DAYS)
)


# ============================================================
# COVARIANCE AND STOCK RISK CONTRIBUTION
# ============================================================

daily_covariance = portfolio_returns.cov()

annual_covariance = (
    daily_covariance * TRADING_DAYS
)

aligned_weights = pd.Series(
    weight_array,
    index=portfolio_returns.columns
)

covariance_weights = (
    annual_covariance @ aligned_weights
)

portfolio_variance = float(
    aligned_weights @ covariance_weights
)

portfolio_standard_deviation = np.sqrt(
    max(portfolio_variance, 0)
)


# Component contribution to portfolio volatility.
risk_contribution = (
    aligned_weights * covariance_weights
)

if portfolio_standard_deviation > 0:

    risk_contribution = (
        risk_contribution / portfolio_standard_deviation
    )


risk_contribution_percentage = (
    risk_contribution / risk_contribution.sum() * 100
    if risk_contribution.sum() != 0
    else risk_contribution * 0
)


risk_table = pd.DataFrame({
    "Ticker": aligned_weights.index,
    "Weight": aligned_weights.values,
    "Risk Contribution (%)": (
        risk_contribution_percentage.values
    ),
})

risk_table["Market"] = risk_table["Ticker"].apply(
    lambda ticker: (
        "India" if ticker.endswith(".NS") else "US"
    )
)

risk_table = risk_table.sort_values(
    "Risk Contribution (%)",
    ascending=False
).reset_index(drop=True)


# ============================================================
# PORTFOLIO PROFITABILITY OVERVIEW
# ============================================================

section("Portfolio profitability overview")

st.caption(
    f"Historical performance of the {selected_strategy} "
    f"strategy based on {len(portfolio_returns):,} "
    "complete trading days."
)


profit_col1, profit_col2, profit_col3 = st.columns(
    3,
    gap="medium"
)

profit_col1.metric(
    "Total historical return",
    f"{total_return:+.2%}",
)

profit_col2.metric(
    "Total profit / loss",
    f"${total_profit_loss:+,.2f}",
)

profit_col3.metric(
    "Annualised return",
    f"{annualised_profitability:+.2%}",
)


value_col1, value_col2 = st.columns(
    2,
    gap="medium"
)

value_col1.metric(
    "Initial investment",
    f"${total_investment:,.2f}",
)

value_col2.metric(
    "Historical ending portfolio value",
    f"${ending_portfolio_value:,.2f}",
)


st.caption(
    "Profit/loss is calculated as historical ending value "
    "minus initial investment. Returns are based on the "
    "selected strategy's historical daily returns and fixed "
    "portfolio weights. Transaction costs, taxes and "
    "rebalancing are not included."
)


# ============================================================
# HISTORICAL RISK OVERVIEW
# ============================================================

section("Historical risk overview")

st.caption(
    f"Strategy: {selected_strategy} · "
    f"Historical observations: {len(portfolio_returns):,} "
    f"complete trading days · "
    f"Investment: ${total_investment:,.2f}"
)

metric_col1, metric_col2, metric_col3, metric_col4 = (
    st.columns(4, gap="medium")
)

metric_col1.metric(
    "Annualised volatility",
    f"{annual_volatility:.2%}",
    delta=f"+{annual_volatility:.2%}",
    delta_color="inverse",
    help="Annualised portfolio volatility. Higher volatility indicates greater risk."
)

metric_col2.metric(
    "Historical 1-day VaR (95%)",
    f"{var_daily:.2%}",
    delta=f"+${var_usd:,.2f}",
    delta_color="inverse",
    help=(
        "Estimated one-day loss threshold at the 95% "
        "historical confidence level. The dollar amount "
        "is based on your entered investment."
    ),
)

metric_col3.metric(
    "Historical 1-day CVaR (95%)",
    f"{cvar_daily:.2%}",
    delta=f"+${cvar_usd:,.2f}",
    delta_color="inverse",
    help=(
        "Average loss among historical observations "
        "in the worst 5% of daily returns. The dollar "
        "amount is based on your entered investment."
    ),
)

metric_col4.metric(
    "Maximum drawdown",
    f"{maximum_drawdown:.2%}",
    delta=f"+{abs(maximum_drawdown):.2%}",
    delta_color="inverse",
    help=(
        "Largest historical percentage decline from "
        "a portfolio peak to a subsequent trough. "
        "The arrow represents drawdown severity."
    ),
)

st.caption(
    "Arrows indicate the magnitude of risk, not a change over time. "
    "Red indicates higher risk. VaR and CVaR are historical "
    "one-trading-day loss estimates. Dollar estimates assume "
    "the entered investment amount is exposed to the selected "
    "portfolio weights."
)

# ============================================================
# PORTFOLIO PERFORMANCE
# ============================================================

section("Historical portfolio performance")

performance_col1, performance_col2 = st.columns(
    [1.2, 0.8],
    gap="large"
)


with performance_col1:

    st.markdown("#### Portfolio value over time")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=portfolio_value.index,
            y=portfolio_value.values,
            mode="lines",
            name="Portfolio value",
            line=dict(
                color=COLORS["blue"],
                width=2.5
            ),
            hovertemplate=(
                "%{x|%d %b %Y}<br>"
                "Value: $%{y:,.2f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        showlegend=False,
        yaxis_title="Portfolio value (USD)",
        xaxis_title=None,
    )

    show_chart(fig, 380)


with performance_col2:

    st.markdown("#### Drawdown history")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values * 100,
            mode="lines",
            name="Drawdown",
            fill="tozeroy",
            line=dict(
                color=COLORS["red"],
                width=1.8
            ),
            fillcolor="rgba(239,68,68,0.15)",
            hovertemplate=(
                "%{x|%d %b %Y}<br>"
                "Drawdown: %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        showlegend=False,
        yaxis_title="Drawdown (%)",
        xaxis_title=None,
    )

    show_chart(fig, 380)


# ============================================================
# ROLLING VOLATILITY
# ============================================================

section("Rolling volatility")

st.caption(
    f"Rolling {ROLLING_WINDOW}-trading-day annualised "
    "volatility calculated from historical daily returns."
)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=rolling_volatility.index,
        y=rolling_volatility.values * 100,
        mode="lines",
        name="Rolling volatility",
        line=dict(
            color=COLORS["purple"],
            width=2
        ),
        hovertemplate=(
            "%{x|%d %b %Y}<br>"
            "Volatility: %{y:.2f}%"
            "<extra></extra>"
        ),
    )
)

fig.update_layout(
    showlegend=False,
    yaxis_title="Annualised volatility (%)",
    xaxis_title=None,
)

show_chart(fig, 360)


# ============================================================
# DOWNSIDE RISK
# ============================================================

section("Downside risk analysis")

risk_col1, risk_col2 = st.columns(
    [1, 1],
    gap="large"
)


with risk_col1:

    st.markdown("#### Historical daily return distribution")

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=portfolio_returns_series * 100,
            nbinsx=45,
            name="Daily returns",
            marker_color=COLORS["blue"],
            opacity=0.85,
            hovertemplate=(
                "Daily return: %{x:.2f}%<br>"
                "Frequency: %{y}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_vline(
        x=var_threshold * 100,
        line_dash="dash",
        line_color=COLORS["red"],
        annotation_text="95% VaR",
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Daily portfolio return (%)",
        yaxis_title="Frequency",
    )

    show_chart(fig, 360)


with risk_col2:

    st.markdown("#### Downside risk summary")

    downside_data = pd.DataFrame({
        "Measure": [
            "Daily VaR (95%)",
            "Daily CVaR (95%)",
            "Annualised volatility",
            "Maximum drawdown",
        ],
        "Percentage": [
            var_daily * 100,
            cvar_daily * 100,
            annual_volatility * 100,
            abs(maximum_drawdown) * 100,
        ],
    })

    fig = go.Figure(
        go.Bar(
            x=downside_data["Percentage"],
            y=downside_data["Measure"],
            orientation="h",
            marker_color=[
                COLORS["red"],
                COLORS["purple"],
                COLORS["blue"],
                COLORS["yellow"],
            ],
            text=[
                f"{value:.2f}%"
                for value in downside_data["Percentage"]
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Percentage",
        yaxis_title=None,
    )

    show_chart(fig, 360)


# ============================================================
# STOCK-LEVEL RISK CONTRIBUTION
# ============================================================

section("Stock-level risk contribution")

st.caption(
    "Shows how much each stock contributes to the "
    "portfolio's total variance-based volatility."
)

risk_col1, risk_col2 = st.columns(
    [1.1, 0.9],
    gap="large"
)


with risk_col1:

    fig = go.Figure(
        go.Bar(
            x=risk_table["Risk Contribution (%)"],
            y=risk_table["Ticker"],
            orientation="h",
            marker_color=[
                COLORS["green"] if market == "India"
                else COLORS["blue"]
                for market in risk_table["Market"]
            ],
            text=[
                f"{value:.2f}%"
                for value in risk_table["Risk Contribution (%)"]
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Risk contribution: %{x:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Contribution to portfolio risk (%)",
        yaxis_title=None,
    )

    show_chart(fig, 390)


with risk_col2:

    st.markdown("#### Stock risk breakdown")

    display_risk = risk_table.copy()

    display_risk["Weight"] = (
        display_risk["Weight"].map(
            lambda value: f"{value:.2%}"
        )
    )

    display_risk["Risk Contribution (%)"] = (
        display_risk["Risk Contribution (%)"].map(
            lambda value: f"{value:.2f}%"
        )
    )

    st.dataframe(
        display_risk[
            [
                "Ticker",
                "Market",
                "Weight",
                "Risk Contribution (%)",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

section("Correlation and diversification")

correlation = portfolio_returns.corr()

fig = go.Figure(
    go.Heatmap(
        z=correlation.values,
        x=correlation.columns,
        y=correlation.index,
        zmin=-1,
        zmax=1,
        colorscale="RdBu",
        colorbar=dict(
            title="Correlation",
        ),
        text=np.round(correlation.values, 2),
        texttemplate="%{text:.2f}",
        hovertemplate=(
            "%{y} vs %{x}<br>"
            "Correlation: %{z:.3f}"
            "<extra></extra>"
        ),
    )
)

fig.update_layout(
    xaxis_title=None,
    yaxis_title=None,
)

show_chart(fig, 490)


# ============================================================
# MARKET EXPOSURE
# ============================================================

section("Market exposure")

market_allocation = allocation.copy()

market_allocation["Market"] = (
    market_allocation["Ticker"].apply(
        lambda ticker: (
            "India" if ticker.endswith(".NS") else "US"
        )
    )
)

market_summary = (
    market_allocation.groupby("Market")["Weight"]
    .sum()
    .reset_index()
)

market_col1, market_col2 = st.columns(
    [0.9, 1.1],
    gap="large"
)


with market_col1:

    for _, row in market_summary.iterrows():

        st.metric(
            f"{row['Market']} allocation",
            f"{row['Weight']:.2%}",
        )


with market_col2:

    fig = go.Figure(
        go.Pie(
            labels=market_summary["Market"],
            values=market_summary["Weight"],
            hole=0.65,
            marker=dict(
                colors=[
                    COLORS["blue"],
                    COLORS["green"],
                ]
            ),
            textinfo="label+percent",
            hovertemplate=(
                "%{label}<br>"
                "Allocation: %{percent}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        showlegend=False,
    )

    show_chart(fig, 300)


# ============================================================
# METHODOLOGY AND DATA NOTES
# ============================================================

section("Methodology and data notes")

with st.expander("How these risk and profitability metrics are calculated"):

    st.markdown(
        """
        **Historical daily portfolio returns**

        Each day's portfolio return is calculated using the
        selected strategy's stock weights and the corresponding
        historical daily stock returns.

        **Total historical return**

        Calculated by compounding the daily portfolio returns
        over the complete historical observation period.

        **Total profit or loss**

        Historical ending portfolio value minus the initial
        investment amount.

        **Annualised return**

        Geometric annualised return calculated using the
        historical compounded return and 252 trading days.

        **Annualised volatility**

        Daily portfolio standard deviation multiplied by
        the square root of 252 trading days.

        **Historical VaR (95%)**

        The negative fifth percentile of historical daily
        portfolio returns.

        **Historical CVaR (95%)**

        The negative average return among observations at or
        below the fifth percentile.

        **Maximum drawdown**

        The largest percentage decline from the initial
        investment or a subsequent historical portfolio peak
        to a later trough.

        **Rolling volatility**

        Standard deviation over the previous 30 trading days,
        annualised using 252 trading days.

        **Stock-level risk contribution**

        Calculated using the annualised covariance matrix
        and portfolio weights. Contributions are expressed
        as a percentage of total portfolio volatility.

        **Simulation assumptions**

        Portfolio weights are held fixed throughout the
        historical simulation. Transaction costs, taxes,
        currency conversion changes and rebalancing are
        not included.
        """
    )


st.caption(
    "Source: datasets/processed/combined_returns_usd.pkl, "
    "results/*_allocation.csv. "
    "Historical estimates are not guarantees of future performance."
)
