
import streamlit as st
from pathlib import Path
import pandas as pd

from components.charts import (
    strategy_return_risk_dotplot,
    strategy_sharpe_lollipop,
    strategy_allocation_heatmap,
    strategy_growth_comparison,
    historical_drawdown_lollipop,
    historical_var_cvar_dotplot,
)

from components.layout import mount_page, section

from components.sources import (
    read_comparison,
    read_all_strategy_allocations,
)

from components.strategy_analysis import (
    run_strategy_simulation,
)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

mount_page(
    document_title="Comparison · Equity desk",
    eyebrow="Review · Same book, same table",
    title="Strategy comparison",
    lede=(
        "Compare seven portfolio strategies using published "
        "optimisation results and consistent historical simulations."
    ),
    heading_icon=(
        Path(__file__).resolve().parents[1]
        / "assets"
        / "strategy_icon.svg"
    ),
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

comparison = read_comparison()

daily_returns, growth, historical_metrics = (
    run_strategy_simulation()
)


# --------------------------------------------------
# STRATEGY SELECTOR
# --------------------------------------------------

section("Research configuration")

all_strategies = list(growth.columns)

selected_strategies = st.multiselect(
    "Select strategies to compare",
    options=all_strategies,
    default=all_strategies,
    help="Select any combination of the seven portfolio strategies.",
)

initial_investment = st.number_input(
    "Initial investment (USD)",
    min_value=100.0,
    max_value=100000000.0,
    value=10000.0,
    step=1000.0,
    format="%.2f",
)

if len(selected_strategies) < 2:
    st.warning("Please select at least two strategies to compare.")
    st.stop()


# --------------------------------------------------
# FILTER HISTORICAL AND PUBLISHED DATA SEPARATELY
# --------------------------------------------------

# All seven strategies have historical simulation results.
selected_metrics = historical_metrics.loc[selected_strategies]

selected_growth = growth[selected_strategies]

# Only the original five strategies have published
# optimisation metrics in final_portfolio_comparison.csv.
published_strategies = [
    strategy
    for strategy in selected_strategies
    if strategy in comparison.columns
]

selected_comparison = comparison[published_strategies]


# --------------------------------------------------
# HISTORICAL PERFORMANCE SNAPSHOT
# --------------------------------------------------

section("Historical performance snapshot")

best_return_strategy = (
    selected_metrics["Historical Annualised Return"].idxmax()
)

lowest_risk_strategy = (
    selected_metrics["Historical Annualised Volatility"].idxmin()
)

best_drawdown_strategy = (
    selected_metrics["Maximum Drawdown"].idxmax()
)

col1, col2, col3, col4 = st.columns(4, gap="medium")

with col1:
    st.metric(
        "Best historical return",
        f"{selected_metrics['Historical Annualised Return'].max():.2%}",
        best_return_strategy,
    )

with col2:
    st.metric(
        "Lowest historical risk",
        f"{selected_metrics['Historical Annualised Volatility'].min():.2%}",
        lowest_risk_strategy,
    )

with col3:
    st.metric(
        "Lowest maximum drawdown",
        f"{selected_metrics['Maximum Drawdown'].max():.2%}",
        best_drawdown_strategy,
    )

with col4:
    st.metric(
        "Strategies selected",
        len(selected_strategies),
    )


# --------------------------------------------------
# HISTORICAL PORTFOLIO GROWTH
# --------------------------------------------------

section("Historical portfolio growth")

growth_chart = strategy_growth_comparison(
    selected_growth,
    initial_investment=initial_investment,
)

st.plotly_chart(
    growth_chart,
    width="stretch",
    config={
        "displayModeBar": False,
        "displaylogo": False,
    },
)

st.caption(
    "Historical simulation using fixed portfolio weights. "
    "All selected strategies use the same historical dates. "
    "Rebalancing, transaction costs and taxes are excluded."
)


# --------------------------------------------------
# PUBLISHED OPTIMISATION PERFORMANCE
# --------------------------------------------------

section("Published optimisation performance")

if not selected_comparison.empty:

    left, right = st.columns(2, gap="large")

    with left:
        st.plotly_chart(
            strategy_return_risk_dotplot(selected_comparison),
            width="stretch",
            config={
                "displayModeBar": False,
                "displaylogo": False,
            },
        )

    with right:
        st.plotly_chart(
            strategy_sharpe_lollipop(selected_comparison),
            width="stretch",
            config={
                "displayModeBar": False,
                "displaylogo": False,
            },
        )

else:
    st.info(
        "Published optimisation metrics are available only "
        "for the original five strategies. Historical results "
        "for the selected experimental strategies are shown separately."
    )


# --------------------------------------------------
# PORTFOLIO ALLOCATION
# --------------------------------------------------

section("Portfolio allocation comparison")

allocations = read_all_strategy_allocations()

selected_allocations = allocations[
    allocations["Strategy"].isin(selected_strategies)
].copy()

st.plotly_chart(
    strategy_allocation_heatmap(selected_allocations),
    width="stretch",
    config={
        "displayModeBar": False,
        "displaylogo": False,
    },
)

st.caption(
    "Allocation percentages across the eight selected US and Indian equities. "
    "Values are standardised to a 0–100 percentage scale."
)


# --------------------------------------------------
# HISTORICAL DOWNSIDE RISK
# --------------------------------------------------

section("Historical downside risk")

risk_left, risk_right = st.columns(2, gap="large")

with risk_left:
    st.plotly_chart(
        historical_drawdown_lollipop(selected_metrics),
        width="stretch",
        config={
            "displayModeBar": False,
            "displaylogo": False,
        },
    )

with risk_right:
    st.plotly_chart(
        historical_var_cvar_dotplot(selected_metrics),
        width="stretch",
        config={
            "displayModeBar": False,
            "displaylogo": False,
        },
    )

st.caption(
    "Maximum drawdown measures the largest historical peak-to-trough "
    "decline. VaR estimates the 95th-percentile daily loss threshold, "
    "while CVaR measures the average loss in the worst 5% of observations. "
    "Higher loss magnitudes indicate greater downside risk."
)


# --------------------------------------------------
# STRATEGY INTELLIGENCE
# --------------------------------------------------

section("Strategy intelligence")

st.caption(
    "Automatically generated research insights based on the "
    "selected strategies, historical simulation and published results."
)


# --------------------------------------------------
# IDENTIFY LEADING STRATEGIES
# --------------------------------------------------

best_historical_return = (
    selected_metrics["Historical Annualised Return"].idxmax()
)

lowest_historical_volatility = (
    selected_metrics["Historical Annualised Volatility"].idxmin()
)

best_downside_protection = (
    selected_metrics["Historical Daily CVaR (95%)"].idxmin()
)

best_drawdown_protection = (
    selected_metrics["Maximum Drawdown"].idxmax()
)

# Published Sharpe leader exists only when at least one
# original strategy is selected.
best_published_sharpe = (
    selected_comparison.loc["Sharpe Ratio"].idxmax()
    if not selected_comparison.empty
    else None
)


# --------------------------------------------------
# DISPLAY STRATEGY LEADERSHIP CARDS
# --------------------------------------------------

intel1, intel2, intel3, intel4 = st.columns(4, gap="medium")

with intel1:
    st.metric(
        "Return leader",
        best_historical_return,
        (
            f"{selected_metrics.loc[best_historical_return, 'Historical Annualised Return']:.2%} "
            "annualised"
        ),
    )

with intel2:
    st.metric(
        "Lowest volatility",
        lowest_historical_volatility,
        (
            f"{selected_metrics.loc[lowest_historical_volatility, 'Historical Annualised Volatility']:.2%}"
        ),
    )

with intel3:

    if best_published_sharpe is not None:

        st.metric(
            "Sharpe leader",
            best_published_sharpe,
            (
                f"{selected_comparison.loc['Sharpe Ratio', best_published_sharpe]:.3f} "
                "published Sharpe"
            ),
        )

    else:

        st.metric(
            "Sharpe leader",
            "N/A",
            "No published metrics available",
        )

with intel4:
    st.metric(
        "Lowest daily CVaR",
        best_downside_protection,
        (
            f"{selected_metrics.loc[best_downside_protection, 'Historical Daily CVaR (95%)']:.2%}"
        ),
    )


# --------------------------------------------------
# PORTFOLIO CONCENTRATION AND MARKET EXPOSURE
# --------------------------------------------------

intelligence_rows = []

for strategy in selected_strategies:

    strategy_data = selected_allocations[
        selected_allocations["Strategy"] == strategy
    ].copy()

    strategy_data = strategy_data.dropna(
        subset=["Ticker", "Allocation (%)"]
    )

    weights = strategy_data["Allocation (%)"]

    total_weight = weights.sum()

    if total_weight <= 0:
        continue

    # Normalise weights for concentration calculations.
    normalised_weights = weights / total_weight

    # Herfindahl-Hirschman Index (0 to 10,000).
    hhi = (
        (normalised_weights ** 2).sum() * 10000
    )

    largest_position = strategy_data.loc[
        strategy_data["Allocation (%)"].idxmax()
    ]

    # India tickers end in .NS; remaining tickers are US equities.
    india_exposure = strategy_data.loc[
        strategy_data["Ticker"].astype(str).str.endswith(".NS"),
        "Allocation (%)",
    ].sum()

    us_exposure = total_weight - india_exposure

    intelligence_rows.append({
        "Strategy": strategy,
        "Largest Holding": largest_position["Ticker"],
        "Largest Position (%)": largest_position["Allocation (%)"],
        "US Exposure (%)": us_exposure / total_weight * 100,
        "India Exposure (%)": india_exposure / total_weight * 100,
        "Concentration HHI": hhi,
    })


intelligence_table = pd.DataFrame(intelligence_rows)

section("Portfolio concentration and market exposure")

if not intelligence_table.empty:

    st.dataframe(
        intelligence_table.set_index("Strategy").style.format({
            "Largest Position (%)": "{:.2f}%",
            "US Exposure (%)": "{:.2f}%",
            "India Exposure (%)": "{:.2f}%",
            "Concentration HHI": "{:.0f}",
        }),
        width="stretch",
    )

else:

    st.info("No portfolio allocation data is available for the selected strategies.")

st.caption(
    "HHI measures portfolio concentration. Lower values indicate "
    "more diversified allocations. US and India exposure is classified "
    "using ticker suffixes, with .NS identifying Indian equities."
)


# --------------------------------------------------
# RESEARCH INTERPRETATION
# --------------------------------------------------

section("Research interpretation")

return_value = selected_metrics.loc[
    best_historical_return,
    "Historical Annualised Return",
]

risk_value = selected_metrics.loc[
    lowest_historical_volatility,
    "Historical Annualised Volatility",
]

cvar_value = selected_metrics.loc[
    best_downside_protection,
    "Historical Daily CVaR (95%)",
]

drawdown_value = selected_metrics.loc[
    best_drawdown_protection,
    "Maximum Drawdown",
]

interpretation = f"""
**1. Historical return leadership**

{best_historical_return} recorded the highest historical annualised
return among the selected strategies, at {return_value:.2%}.

**2. Volatility leadership**

{lowest_historical_volatility} recorded the lowest historical
annualised volatility, at {risk_value:.2%}.

**3. Downside protection**

{best_downside_protection} recorded the lowest historical daily
CVaR at 95% confidence, at {cvar_value:.2%}.

{best_drawdown_protection} recorded the least severe maximum
historical drawdown, at {drawdown_value:.2%}.
"""

if best_published_sharpe is not None:

    sharpe_value = selected_comparison.loc[
        "Sharpe Ratio",
        best_published_sharpe,
    ]

    interpretation += f"""

**4. Published risk-adjusted performance**

{best_published_sharpe} has the highest published Sharpe ratio,
at {sharpe_value:.3f}. This is based on the published optimisation
comparison rather than the historical simulation.
"""

else:

    interpretation += """

**4. Published risk-adjusted performance**

No original strategies with published Sharpe metrics are currently
selected. Therefore, a published Sharpe leader cannot be identified.
"""

interpretation += """

**5. Research takeaway**

The strategy with the highest return is not necessarily the strategy
with the lowest risk. Compare return, volatility, Sharpe ratio,
drawdown and CVaR together before evaluating the overall portfolio.
"""

st.markdown(interpretation)

st.caption(
    "These are historical and published model comparisons, not "
    "forecasts or guarantees of future investment performance."
)


# --------------------------------------------------
# PUBLISHED OPTIMISATION FIGURES
# --------------------------------------------------

section("Published optimisation figures")

if not selected_comparison.empty:

    table = selected_comparison.copy()

    formats = {
        "Expected Annual Return": ".2%",
        "Annual Portfolio Risk": ".2%",
        "Annual Risk-Free Rate": ".2%",
        "Sharpe Ratio": ".3f",
        "Total Allocation": ".4f",
    }

    display = table.T

    for column, spec in formats.items():

        if column in display.columns:

            display[column] = display[column].map(
                lambda value, spec=spec: (
                    format(value, spec)
                    if pd.notna(value)
                    else "N/A"
                )
            )

    st.dataframe(
        display,
        width="stretch",
    )

    st.caption(
        "Source: results/final_portfolio_comparison.csv. "
        "Published optimisation figures are separate from the "
        "historical simulation metrics above."
    )

else:

    st.info(
        "No published optimisation figures are available for the "
        "currently selected experimental strategies. Their historical "
        "simulation results are presented above."
    )
