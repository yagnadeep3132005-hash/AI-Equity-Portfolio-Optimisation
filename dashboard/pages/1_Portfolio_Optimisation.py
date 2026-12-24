
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path as FilePath

from components.charts import weight_bars
from components.layout import mount_page, section
from components.metrics import load_allocation, load_performance


# ==================================================
# PAGE HEADER
# ==================================================

mount_page(
    document_title="Allocation · Equity desk",
    eyebrow="Portfolio · Published allocation",
    title="Strategy weights",
    lede=(
        "Explore how each optimisation strategy distributes "
        "your investment across US and Indian equities."
    ),
    heading_icon=str(
        FilePath(__file__).resolve().parents[1]
        / "assets"
        / "allocation_icon.svg"
    ),
)


# ==================================================
# AVAILABLE PORTFOLIO STRATEGIES
# ==================================================

algorithms = {
    "Minimum variance": {
        "allocation": "minimum_variance_allocation.csv",
        "performance": "minimum_variance_performance.csv",
    },
    "Maximum Sharpe": {
        "allocation": "combined_max_sharpe_allocation.csv",
        "performance": "combined_max_sharpe_performance.csv",
    },
    "Hierarchical risk parity": {
        "allocation": "hrp_allocation.csv",
        "performance": "hrp_performance.csv",
    },
    "Genetic algorithm": {
        "allocation": "ga_allocation.csv",
        "performance": "ga_performance.csv",
    },
    "Particle swarm": {
        "allocation": "pso_allocation.csv",
        "performance": "pso_performance.csv",
    },
}


# ==================================================
# STRATEGY SELECTION
# ==================================================

selected = st.selectbox(
    "Published strategy",
    list(algorithms),
)

files = algorithms[selected]

allocation = load_allocation(files["allocation"])
performance = load_performance(files["performance"])

if allocation is None or performance is None:
    st.error("The allocation or performance file could not be loaded.")
    st.stop()

if allocation.empty:
    st.error("The selected strategy has no allocation records.")
    st.stop()


# ==================================================
# NORMALISE ALLOCATION DATA
# ==================================================

allocation = allocation.copy()

if "Ticker" not in allocation.columns:
    st.error("The allocation file does not contain a Ticker column.")
    st.stop()

if "Weight" not in allocation.columns:
    st.error("The allocation file does not contain a Weight column.")
    st.stop()

# Remove missing records before converting ticker values to strings.
allocation = allocation.dropna(
    subset=["Ticker", "Weight"]
).copy()

allocation["Ticker"] = allocation["Ticker"].astype(str)

allocation["Weight"] = pd.to_numeric(
    allocation["Weight"],
    errors="coerce",
)

allocation = allocation.dropna(
    subset=["Weight"]
).copy()

# Convert percentage weights to decimals when necessary.
if allocation["Weight"].sum() > 1.5:
    allocation["Weight"] = allocation["Weight"] / 100

# Identify the market from the ticker.
allocation["Market"] = allocation["Ticker"].apply(
    lambda ticker: "India" if ticker.endswith(".NS") else "US"
)


# ==================================================
# INVESTMENT PLANNER
# ==================================================

section(
    "Investment planner",
    "Enter an investment amount to see how much capital "
    "each selected equity would receive.",
)

total_investment = st.number_input(
    "Total investment amount (USD)",
    min_value=0.0,
    value=500.0,
    step=100.0,
    format="%.2f",
)

# Calculate dollar allocation for each stock.
allocation["Investment (USD)"] = (
    allocation["Weight"] * total_investment
)

st.caption(
    "The selected strategy's saved portfolio weights are applied "
    "to your chosen investment amount. No optimisation is performed here."
)

st.caption(
    f"Allocation file: `{files['allocation']}` · "
    f"Performance file: `{files['performance']}`"
)


# ==================================================
# PORTFOLIO PERFORMANCE METRICS
# ==================================================

section(
    "Strategy performance",
    "Published performance metrics for the selected optimisation strategy.",
)

metric_columns = st.columns(
    max(1, min(len(performance), 4))
)

for index, (_, row) in enumerate(performance.iterrows()):

    name = str(row["Metric"])
    value = float(row["Value"])

    if "Sharpe" in name:
        shown = f"{value:.3f}"

    elif "Allocation" in name:
        shown = f"{value:.4f}"

    else:
        shown = f"{value:.2%}"

    with metric_columns[index % len(metric_columns)]:
        st.metric(
            name,
            shown,
            border=True,
        )


# ==================================================
# MARKET ALLOCATION
# ==================================================

section(
    "Market allocation",
    "Geographical distribution of your selected portfolio.",
)

india_weight = allocation.loc[
    allocation["Market"] == "India",
    "Weight",
].sum()

us_weight = allocation.loc[
    allocation["Market"] == "US",
    "Weight",
].sum()

market_col, chart_col = st.columns(
    [0.9, 1.1],
    gap="large",
)

with market_col:

    st.metric(
        "UNITED STATES EQUITIES",
        f"{us_weight:.2%}",
        border=True,
    )

    st.metric(
        "INDIAN EQUITIES",
        f"{india_weight:.2%}",
        border=True,
    )

with chart_col:

    market_fig = go.Figure(
        data=[
            go.Pie(
                labels=["United States", "India"],
                values=[us_weight, india_weight],
                hole=0.68,
                marker=dict(
                    colors=["#3B82F6", "#22C55E"],
                    line=dict(
                        color="#0B0F19",
                        width=3,
                    ),
                ),
                textinfo="label+percent",
                textposition="outside",
                hovertemplate=(
                    "%{label}: %{value:.2%}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    market_fig.update_layout(
        title={
            "text": "Geographical portfolio distribution",
            "x": 0.5,
            "xanchor": "center",
        },
        height=350,
        showlegend=False,
        margin=dict(t=65, b=35, l=45, r=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D1D5DB"),
        annotations=[
            dict(
                text="MARKET<br>DISTRIBUTION",
                x=0.5,
                y=0.5,
                font=dict(
                    size=12,
                    color="#9CA3AF",
                ),
                showarrow=False,
            )
        ],
    )

    st.plotly_chart(
        market_fig,
        width="stretch",
        config={
            "displayModeBar": False,
            "displaylogo": False,
        },
    )


# ==================================================
# INDIVIDUAL STOCK ALLOCATION
# ==================================================

section(
    "Equity allocation",
    "Explore how your investment is distributed across individual stocks.",
)

# Sort stocks by their portfolio weights.
ordered = (
    allocation
    .sort_values(
        "Weight",
        ascending=False,
    )
    .reset_index(drop=True)
    .copy()
)

# Prepare table data.
display_columns = [
    "Ticker",
    "Market",
    "Weight",
    "Investment (USD)",
]

display_data = ordered[display_columns].copy()

# Place the chart and table in equally sized columns.
chart_col, table_col = st.columns(
    [1, 1],
    gap="large",
)

with chart_col:

    st.markdown("### Allocation by stock")
    st.caption("Portfolio weight of each invested equity.")

    # Generate the horizontal allocation chart.
    fig = weight_bars(
        ordered,
        selected,
    )

    # Align the chart content with the table heading.
    fig.update_layout(
        height=390,
        margin=dict(
            l=90,
            r=55,
            t=5,
            b=45,
        ),
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displayModeBar": False,
            "displaylogo": False,
        },
    )

with table_col:

    st.markdown("### Allocation breakdown")
    st.caption("Dollar amount assigned to each equity.")

    st.dataframe(
        display_data,
        width="stretch",
        height="content",
        hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn(
                "Ticker",
                width="medium",
            ),
            "Market": st.column_config.TextColumn(
                "Market",
                width="small",
            ),
            "Weight": st.column_config.NumberColumn(
                "Portfolio weight",
                format="percent",
            ),
            "Investment (USD)": st.column_config.NumberColumn(
                "Investment (USD)",
                format="$%.2f",
            ),
        },
    )

# Count active holdings.
active = int(
    (allocation["Weight"] > 1e-4).sum()
)

st.caption(
    f"{active} of {len(allocation)} equities currently "
    "have an active allocation."
)


# ==================================================
# DIVERSIFICATION ANALYSIS
# ==================================================

section(
    "Diversification analysis",
    "Understand how concentrated or diversified the selected portfolio is.",
)

weights = allocation["Weight"].dropna()

positive_weights = weights[weights > 0]

largest_holding = (
    positive_weights.max()
    if not positive_weights.empty
    else 0
)

top_three = (
    positive_weights.nlargest(3).sum()
    if not positive_weights.empty
    else 0
)

effective_holdings = (
    1 / positive_weights.pow(2).sum()
    if not positive_weights.empty
    else 0
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Largest holding",
        f"{largest_holding:.2%}",
        border=True,
    )

with col2:

    st.metric(
        "Top 3 concentration",
        f"{top_three:.2%}",
        border=True,
    )

with col3:

    st.metric(
        "Effective holdings",
        f"{effective_holdings:.2f}",
        border=True,
    )


# ==================================================
# PORTFOLIO CONCENTRATION VISUALISATION
# ==================================================

section(
    "Portfolio concentration",
    "See how much of the portfolio is held by its largest positions.",
)

other_top_two = max(
    top_three - largest_holding,
    0,
)

remaining_allocation = max(
    weights.sum() - top_three,
    0,
)

concentration_fig = go.Figure()

concentration_fig.add_trace(
    go.Bar(
        name="Largest holding",
        y=["Portfolio"],
        x=[largest_holding],
        orientation="h",
        marker_color="#3B82F6",
        hovertemplate=(
            "Largest holding: %{x:.2%}"
            "<extra></extra>"
        ),
    )
)

concentration_fig.add_trace(
    go.Bar(
        name="Other top 2 holdings",
        y=["Portfolio"],
        x=[other_top_two],
        orientation="h",
        marker_color="#22C55E",
        hovertemplate=(
            "Other top 2: %{x:.2%}"
            "<extra></extra>"
        ),
    )
)

concentration_fig.add_trace(
    go.Bar(
        name="Remaining holdings",
        y=["Portfolio"],
        x=[remaining_allocation],
        orientation="h",
        marker_color="#64748B",
        hovertemplate=(
            "Remaining: %{x:.2%}"
            "<extra></extra>"
        ),
    )
)

concentration_fig.update_layout(
    barmode="stack",
    height=190,
    showlegend=True,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.15,
        xanchor="center",
        x=0.5,
    ),
    margin=dict(
        t=55,
        b=40,
        l=20,
        r=20,
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#D1D5DB"),
)

concentration_fig.update_xaxes(
    title="Portfolio allocation",
    tickformat=".0%",
    range=[0, 1],
    showgrid=True,
    gridcolor="rgba(148,163,184,0.12)",
)

concentration_fig.update_yaxes(
    showticklabels=False,
    showgrid=False,
)

st.plotly_chart(
    concentration_fig,
    width="stretch",
    config={
        "displayModeBar": False,
        "displaylogo": False,
    },
)
