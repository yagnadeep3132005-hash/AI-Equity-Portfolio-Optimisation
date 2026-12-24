
"""Institutional single-name equity research page."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from components.charts import price_lines
from components.layout import mount_page, section
from components.sources import read_prices
from components.theme import (
    FONT,
    INK,
    MUTED,
    HAIRLINE,
    GOLD,
    SERIES,
)


# ============================================================
# PAGE HEADER
# ============================================================

mount_page(
    document_title="Single names · Equity desk",
    eyebrow="Research · Individual equity analysis",
    title="Single-name research",
    lede=(
        "Examine individual US and Indian equities through "
        "price history, relative performance, volatility "
        "and historical downside risk."
    ),
    heading_icon=(
        Path(__file__).resolve().parents[1]
        / "assets"
        / "stock_icon.svg"
    ),
)


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

prices = read_prices().copy()

prices["Date"] = pd.to_datetime(prices["Date"])

prices = prices.sort_values("Date").set_index("Date")

tickers = prices.columns.tolist()

if not tickers:
    st.error("No equity price columns were found in the price dataset.")
    st.stop()

prices = prices.apply(pd.to_numeric, errors="coerce")

# Calculate daily percentage returns.
daily_returns = prices.pct_change(fill_method=None)

daily_returns = daily_returns.replace(
    [np.inf, -np.inf],
    np.nan,
)


# ============================================================
# RESEARCH CONFIGURATION
# ============================================================

section("Research configuration")

selected_tickers = st.multiselect(
    "Select equities",
    options=tickers,
    default=tickers,
    help="Select one or more US and Indian equities to analyse.",
)

if not selected_tickers:
    st.info("Select at least one equity to begin your analysis.")
    st.stop()

selected_prices = prices[selected_tickers]

selected_returns = daily_returns[selected_tickers]

# Use common complete observations for comparisons.
complete_returns = selected_returns.dropna(how="any")


# ============================================================
# PERFORMANCE CALCULATIONS
# ============================================================

performance_rows = []

for ticker in selected_tickers:

    series = selected_prices[ticker].dropna()

    returns = selected_returns[ticker].dropna()

    if series.empty:
        continue

    first_close = float(series.iloc[0])
    last_close = float(series.iloc[-1])

    price_change = (
        last_close / first_close - 1
        if first_close != 0
        else np.nan
    )

    annualised_volatility = (
        returns.std() * np.sqrt(252)
        if len(returns) > 1
        else np.nan
    )

    # Rebased wealth series for maximum drawdown.
    wealth = (1 + returns).cumprod()

    if not wealth.empty:

        wealth = pd.concat([
            pd.Series(
                [1.0],
                index=[
                    returns.index[0] - pd.Timedelta(days=1)
                ],
            ),
            wealth,
        ])

        drawdown = wealth / wealth.cummax() - 1

        maximum_drawdown = drawdown.min()

    else:
        maximum_drawdown = np.nan

    # Annualised historical return.
    if len(returns) > 0:

        annualised_return = (
            (1 + returns).prod()
            ** (252 / len(returns))
            - 1
        )

    else:
        annualised_return = np.nan

    performance_rows.append({
        "Ticker": ticker,
        "First Close (USD)": first_close,
        "Latest Close (USD)": last_close,
        "Price Change": price_change,
        "Annualised Return": annualised_return,
        "Annualised Volatility": annualised_volatility,
        "Maximum Drawdown": maximum_drawdown,
        "Observations": len(series),
    })


performance = pd.DataFrame(performance_rows)

if performance.empty:
    st.error("No valid price observations are available.")
    st.stop()


# ============================================================
# RESEARCH SNAPSHOT
# ============================================================

section("Equity research snapshot")

best_performer = performance.loc[
    performance["Price Change"].idxmax()
]

valid_volatility = performance.dropna(
    subset=["Annualised Volatility"]
)

if valid_volatility.empty:
    st.error("Insufficient return observations to calculate volatility.")
    st.stop()

highest_volatility = valid_volatility.loc[
    valid_volatility["Annualised Volatility"].idxmax()
]

lowest_volatility = valid_volatility.loc[
    valid_volatility["Annualised Volatility"].idxmin()
]

col1, col2, col3, col4 = st.columns(4, gap="medium")

with col1:
    st.metric(
        "Equities selected",
        len(performance),
    )

with col2:
    st.metric(
        "Best price performer",
        best_performer["Ticker"],
        f"{best_performer['Price Change']:.2%}",
    )

with col3:
    st.metric(
        "Lowest volatility",
        lowest_volatility["Ticker"],
        f"{lowest_volatility['Annualised Volatility']:.2%}",
    )

with col4:
    st.metric(
        "Highest volatility",
        highest_volatility["Ticker"],
        f"{highest_volatility['Annualised Volatility']:.2%}",
    )


# ============================================================
# INDIVIDUAL PRICE HISTORY
# ============================================================

section("Historical price development")

price_chart = price_lines(
    prices.reset_index(),
    selected_tickers,
)

price_chart.update_layout(
    title={
        "text": "Historical closing prices · USD",
        "x": 0.01,
        "xanchor": "left",
    },
)

st.plotly_chart(
    price_chart,
    width="stretch",
    config={
        "displayModeBar": False,
        "displaylogo": False,
    },
)

st.caption(
    "Closing prices are expressed in USD. Indian equity prices "
    "have already been converted using the project's processed "
    "exchange-rate data. Missing market sessions remain gaps."
)


# ============================================================
# NORMALISED PERFORMANCE
# ============================================================

section(
    "Relative equity performance",
    "Each equity starts at an index value of 100. This allows "
    "stocks with different starting prices to be compared."
)

normalised_prices = selected_prices.copy()

for ticker in selected_tickers:

    valid = normalised_prices[ticker].dropna()

    if valid.empty:
        continue

    first_value = valid.iloc[0]

    if first_value != 0:

        normalised_prices[ticker] = (
            normalised_prices[ticker] / first_value
        ) * 100


fig = go.Figure()

for i, ticker in enumerate(selected_tickers):

    fig.add_trace(
        go.Scatter(
            x=normalised_prices.index,
            y=normalised_prices[ticker],
            name=ticker,
            mode="lines",
            connectgaps=False,
            line={
                "width": 2,
                "color": SERIES[i % len(SERIES)],
            },
            hovertemplate=(
                "<b>%{fullData.name}</b><br>"
                "Date: %{x|%d %b %Y}<br>"
                "Indexed value: %{y:.2f}"
                "<extra></extra>"
            ),
        )
    )


fig.add_hline(
    y=100,
    line_dash="dot",
    line_color=HAIRLINE,
    annotation_text="Starting value",
    annotation_position="top left",
)

fig.update_layout(
    title={
        "text": "Indexed equity performance · Base 100",
        "x": 0.01,
    },
    xaxis_title="Date",
    yaxis_title="Indexed value",
    hovermode="x unified",
)

st.plotly_chart(
    fig,
    width="stretch",
    config={
        "displayModeBar": False,
        "displaylogo": False,
    },
)


# ============================================================
# VOLATILITY AND DOWNSIDE RISK
# ============================================================

section("Equity risk profile")

risk_data = performance[
    [
        "Ticker",
        "Annualised Volatility",
        "Maximum Drawdown",
    ]
].copy()

risk_data = risk_data.dropna(
    subset=["Annualised Volatility", "Maximum Drawdown"]
)

risk_fig = go.Figure()

risk_fig.add_trace(
    go.Bar(
        x=risk_data["Ticker"],
        y=risk_data["Annualised Volatility"],
        name="Annualised volatility",
        marker={
            "color": [
                SERIES[i % len(SERIES)]
                for i in range(len(risk_data))
            ],
            "line": {"width": 0},
        },
        text=risk_data["Annualised Volatility"].apply(
            lambda value: f"{value:.1%}"
        ),
        textposition="outside",
        textfont={
            "color": INK,
            "size": 11,
        },
        cliponaxis=False,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Annualised volatility: %{y:.2%}"
            "<extra></extra>"
        ),
    )
)

risk_fig.update_layout(
    title={
        "text": "Annualised historical volatility",
        "x": 0.01,
    },
    xaxis_title=None,
    yaxis_title="Volatility",
    showlegend=False,
)

risk_fig.update_yaxes(
    tickformat=".1%",
    rangemode="tozero",
)

st.plotly_chart(
    risk_fig,
    width="stretch",
    config={
        "displayModeBar": False,
        "displaylogo": False,
    },
)


# ============================================================
# DAILY RETURN CORRELATION
# ============================================================

section(
    "Equity return correlation",
    "Correlation measures how closely the daily returns of "
    "two equities have moved together over the common observation period."
)

if len(selected_tickers) >= 2 and len(complete_returns) >= 2:

    correlation = complete_returns.corr()

    correlation_fig = go.Figure(
        go.Heatmap(
            z=correlation.values,
            x=correlation.columns.tolist(),
            y=correlation.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, "#B85C65"],
                [0.5, "#172235"],
                [1.0, "#D6AA50"],
            ],
            text=[
                [f"{value:.2f}" for value in row]
                for row in correlation.values
            ],
            texttemplate="%{text}",
            textfont={
                "size": 11,
                "color": INK,
            },
            colorbar={
                "title": "Correlation",
                "thickness": 12,
            },
            hovertemplate=(
                "%{y} vs %{x}<br>"
                "Correlation: %{z:.3f}"
                "<extra></extra>"
            ),
            xgap=3,
            ygap=3,
        )
    )

    correlation_fig.update_layout(
        title={
            "text": "Daily return correlation matrix",
            "x": 0.01,
        },
        height=max(380, len(selected_tickers) * 55 + 160),
    )

    correlation_fig.update_xaxes(
        side="top",
        tickangle=-25,
    )

    correlation_fig.update_yaxes(
        autorange="reversed",
    )

    st.plotly_chart(
        correlation_fig,
        width="stretch",
        config={
            "displayModeBar": False,
            "displaylogo": False,
        },
    )

else:

    st.info(
        "Select at least two equities with sufficient common "
        "daily return observations to calculate correlations."
    )


# ============================================================
# EQUITY PERFORMANCE TABLE
# ============================================================

section(
    "Equity performance statistics",
    "Historical statistics calculated from the available price observations."
)

st.dataframe(
    performance,
    width="stretch",
    hide_index=True,
    column_config={
        "Ticker": st.column_config.TextColumn(
            "Equity",
        ),
        "First Close (USD)": st.column_config.NumberColumn(
            "First close",
            format="$%.2f",
        ),
        "Latest Close (USD)": st.column_config.NumberColumn(
            "Latest close",
            format="$%.2f",
        ),
        "Price Change": st.column_config.NumberColumn(
            "Total price change",
            format="percent",
        ),
        "Annualised Return": st.column_config.NumberColumn(
            "Annualised return",
            format="percent",
        ),
        "Annualised Volatility": st.column_config.NumberColumn(
            "Annualised volatility",
            format="percent",
        ),
        "Maximum Drawdown": st.column_config.NumberColumn(
            "Maximum drawdown",
            format="percent",
        ),
        "Observations": st.column_config.NumberColumn(
            "Observations",
            format="%d",
        ),
    },
)


# ============================================================
# METHODOLOGY NOTES
# ============================================================

with st.expander("Methodology and interpretation"):

    st.markdown(
        """
        **Price change**

        Calculated as the latest available close divided by the
        first available close, minus one. Dividends and corporate
        action adjustments are not separately included here.

        **Annualised return**

        Compounded from observed daily price returns using 252
        trading days per year.

        **Annualised volatility**

        Standard deviation of daily returns multiplied by the
        square root of 252.

        **Maximum drawdown**

        The largest observed percentage decline from a previous
        running peak.

        **Correlation**

        Pearson correlation between daily returns over the common
        complete observation dates. Values range from -1 to +1.

        These are historical descriptive statistics, not forecasts
        or guarantees of future performance.
        """
    )
