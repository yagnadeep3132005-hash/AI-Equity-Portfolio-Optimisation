
"""Plotly figures styled for the research desk."""

import pandas as pd
import plotly.graph_objects as go

from components.theme import (
    FONT,
    GOLD,
    HAIRLINE,
    INK,
    MONO,
    MUTED,
    SERIES,
    SERIF,
)


# --------------------------------------------------
# SHARED CHART THEME
# --------------------------------------------------

def apply_chart_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent typography, spacing, and chart chrome."""

    fig.update_layout(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "color": MUTED, "size": 12},
        title={
            "font": {"family": SERIF, "color": INK, "size": 17},
            "x": 0,
            "xanchor": "left",
            "y": 0.98,
            "yanchor": "top",
            "pad": {"l": 0, "b": 12},
        },
        margin={"l": 65, "r": 25, "t": 100, "b": 65},
        height=height,
        colorway=SERIES,
        hoverlabel={
            "bgcolor": "#121a28",
            "bordercolor": "#3a4a62",
            "font": {"family": FONT, "size": 12, "color": INK},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.08,
            "x": 0,
            "xanchor": "left",
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"family": FONT, "size": 11, "color": MUTED},
            "itemwidth": 75,
        },
        bargap=0.28,
        uniformtext_minsize=10,
        uniformtext_mode="hide",
    )

    axis = {
        "gridcolor": HAIRLINE,
        "zeroline": False,
        "showline": False,
        "automargin": True,
        "tickfont": {"family": MONO, "size": 10, "color": MUTED},
        "title_font": {"family": FONT, "size": 11, "color": MUTED},
        "title_standoff": 12,
    }

    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)

    return fig


# --------------------------------------------------
# PORTFOLIO ALLOCATION CHARTS
# --------------------------------------------------

def allocation_donut(allocation: pd.DataFrame, title: str) -> go.Figure:

    held = (
        allocation.loc[allocation["Weight"] > 1e-4]
        .dropna(subset=["Ticker", "Weight"])
        .sort_values("Weight", ascending=False)
    )

    fig = go.Figure(
        go.Pie(
            labels=held["Ticker"].astype(str),
            values=held["Weight"],
            hole=0.66,
            sort=False,
            direction="clockwise",
            textinfo="none",
            hovertemplate="%{label}<br>%{percent:.2%}<extra></extra>",
            marker={"line": {"color": "#070b12", "width": 2}},
        )
    )

    fig.update_layout(title={"text": title}, showlegend=True)

    fig = apply_chart_theme(fig, height=390)

    fig.update_layout(
        margin={"l": 20, "r": 150, "t": 85, "b": 25},
        legend={
            "orientation": "v",
            "x": 1.02,
            "xanchor": "left",
            "y": 0.5,
            "yanchor": "middle",
            "font": {"size": 10, "color": MUTED},
            "bgcolor": "rgba(0,0,0,0)",
        },
    )

    return fig


def weight_bars(allocation: pd.DataFrame, title: str) -> go.Figure:

    # Include only stocks with a meaningful allocation.
    held = (
        allocation.dropna(subset=["Ticker", "Weight"])
        .loc[lambda df: df["Weight"] > 1e-4]
        .sort_values("Weight", ascending=True)
    )

    max_weight = held["Weight"].max() if not held.empty else 0

    chart_height = max(340, len(held) * 48 + 100)

    fig = go.Figure(
        go.Bar(
            x=held["Weight"],
            y=held["Ticker"].astype(str),
            orientation="h",
            marker=dict(
                color=GOLD,
                line=dict(width=0),
            ),
            text=held["Weight"].apply(lambda x: f"{x:.2%}"),
            textposition="outside",
            textfont=dict(
                color="#E5E7EB",
                size=12,
            ),
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Portfolio weight: %{x:.2%}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=None,
        showlegend=False,
        height=chart_height,
        bargap=0.28,
        margin=dict(
            l=15,
            r=65,
            t=15,
            b=55,
        ),
    )

    fig.update_xaxes(
        tickformat=".1%",
        title=dict(
            text="Portfolio weight",
            standoff=12,
        ),
        range=[
            0,
            max_weight * 1.20 if max_weight > 0 else 1,
        ],
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=False,
        automargin=True,
    )

    fig.update_yaxes(
        title=None,
        showgrid=False,
        automargin=True,
        categoryorder="trace",
    )

    return apply_chart_theme(fig, height=chart_height)


# --------------------------------------------------
# PUBLISHED STRATEGY COMPARISON
# --------------------------------------------------

def strategy_return_risk(comparison: pd.DataFrame) -> go.Figure:

    strategies = list(comparison.columns)

    fig = go.Figure()

    fig.add_bar(
        name="Expected annual return",
        x=strategies,
        y=comparison.loc["Expected Annual Return"],
        marker_color=SERIES[0],
        hovertemplate="%{x}<br>%{y:.2%}<extra></extra>",
    )

    fig.add_bar(
        name="Annual portfolio risk",
        x=strategies,
        y=comparison.loc["Annual Portfolio Risk"],
        marker_color=SERIES[1],
        hovertemplate="%{x}<br>%{y:.2%}<extra></extra>",
    )

    fig.update_layout(
        barmode="group",
        title={"text": "Published return and risk"},
    )

    fig.update_xaxes(tickangle=-15)
    fig.update_yaxes(tickformat=".1%")

    return apply_chart_theme(fig, height=400)


def strategy_sharpe(comparison: pd.DataFrame) -> go.Figure:

    sharpe = comparison.loc["Sharpe Ratio"]

    colours = [
        "#3dbe8b" if value >= 0 else "#f07178"
        for value in sharpe
    ]

    fig = go.Figure(
        go.Bar(
            x=list(comparison.columns),
            y=sharpe,
            marker={"color": colours, "line": {"width": 0}},
            hovertemplate="%{x}<br>%{y:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title={"text": "Published Sharpe ratio"},
        showlegend=False,
    )

    fig.update_xaxes(tickangle=-15)

    fig.update_yaxes(
        zeroline=True,
        zerolinecolor=HAIRLINE,
        tickformat=".2f",
    )

    return apply_chart_theme(fig, height=360)


# --------------------------------------------------
# ASSET PRICE CHART
# --------------------------------------------------

def price_lines(prices: pd.DataFrame, tickers: list[str]) -> go.Figure:

    fig = go.Figure()

    for ticker in tickers:

        if ticker not in prices.columns:
            continue

        series = prices[["Date", ticker]].dropna()

        if series.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=series["Date"],
                y=series[ticker],
                name=ticker,
                mode="lines",
                line={"width": 1.7},
                connectgaps=False,
                hovertemplate=(
                    "%{x|%d %b %Y}<br>"
                    + ticker
                    + " %{y:.2f} USD<extra></extra>"
                ),
            )
        )

    fig.update_layout(title={"text": "Close, US dollars"})

    fig.update_yaxes(
        title="USD",
        tickprefix="$",
        separatethousands=True,
    )

    return apply_chart_theme(fig, height=440)


# --------------------------------------------------
# ASSET RISK-RETURN CHART
# --------------------------------------------------

def asset_risk_return(stats: pd.DataFrame) -> go.Figure:
    """Scatter of published annual return and volatility."""

    clean = stats.dropna(
        subset=["Ticker", "Annual_Volatility", "Annual_Returns"]
    ).copy()

    clean["Ticker"] = clean["Ticker"].astype(str)

    groups = {
        "United States": ~clean["Ticker"].str.endswith(".NS"),
        "India": clean["Ticker"].str.endswith(".NS"),
    }

    fig = go.Figure()

    for name, mask in groups.items():

        subset = clean.loc[mask]

        fig.add_trace(
            go.Scatter(
                x=subset["Annual_Volatility"],
                y=subset["Annual_Returns"],
                mode="markers+text",
                name=name,
                text=subset["Ticker"],
                textposition="top center",
                textfont={"size": 10, "color": INK},
                cliponaxis=False,
                marker={"size": 11, "line": {"width": 0}},
                hovertemplate=(
                    "%{text}<br>"
                    "Volatility %{x:.2%}<br>"
                    "Return %{y:.2%}<extra></extra>"
                ),
            )
        )

    fig.update_layout(title={"text": "Asset return and volatility"})

    fig.update_xaxes(
        title="Annual volatility",
        tickformat=".1%",
        zeroline=True,
    )

    fig.update_yaxes(
        title="Annual return",
        tickformat=".1%",
        zeroline=True,
    )

    return apply_chart_theme(fig, height=450)


# --------------------------------------------------
# MACHINE LEARNING MODEL ERROR CHART
# --------------------------------------------------

def model_error_bars(metrics: pd.DataFrame) -> go.Figure:

    fig = go.Figure(
        go.Bar(
            x=metrics["Algorithm"],
            y=metrics["RMSE"],
            marker={
                "color": SERIES[: len(metrics)],
                "line": {"width": 0},
            },
            hovertemplate="%{x}<br>RMSE %{y:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title={"text": "Published test RMSE"},
        showlegend=False,
    )

    fig.update_xaxes(tickangle=-15)
    fig.update_yaxes(title="RMSE", tickformat=".3f")

    return apply_chart_theme(fig, height=370)


# --------------------------------------------------
# STRATEGY ALLOCATION HEATMAP
# --------------------------------------------------

def strategy_allocation_heatmap(allocations: pd.DataFrame) -> go.Figure:
    """Institutional-style portfolio allocation matrix."""

    # Seven strategies for the Strategy Comparison page.
    # Pages containing only the original five will continue to work.
    strategy_order = [
        "Minimum Variance",
        "Maximum Sharpe",
        "HRP",
        "Genetic Algorithm",
        "Particle Swarm",
        "Diversified GA (30% cap)",
        "Diversified PSO (30% cap)",
    ]

    pivot = allocations.pivot(
        index="Strategy",
        columns="Ticker",
        values="Allocation (%)",
    ).fillna(0)

    available_strategies = [
        strategy
        for strategy in strategy_order
        if strategy in pivot.index
    ]

    if not available_strategies:
        raise ValueError(
            "No recognised portfolio strategies were found "
            "in the allocation data."
        )

    pivot = pivot.loc[available_strategies]

    # Keep the allocation matrix in percentage units.
    values = pivot.to_numpy()

    # Use a dash for zero allocations to reduce visual clutter.
    cell_text = [
        [
            f"{value:.1f}%" if value >= 0.05 else "—"
            for value in row
        ]
        for row in values
    ]

    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale=[
                [0.0, "#111827"],
                [0.15, "#263449"],
                [0.45, "#80652e"],
                [1.0, "#E2B95B"],
            ],
            zmin=0,
            zmax=max(60, float(values.max())),
            text=cell_text,
            texttemplate="%{text}",
            textfont={
                "size": 11,
                "color": "#F1F5F9",
            },
            xgap=4,
            ygap=5,
            colorbar={
                "title": {
                    "text": "Weight (%)",
                    "side": "right",
                },
                "thickness": 10,
                "len": 0.75,
                "outlinewidth": 0,
            },
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Asset: %{x}<br>"
                "Allocation: %{z:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title={"text": "Portfolio allocation matrix"},
        xaxis_title=None,
        yaxis_title=None,
    )

    fig.update_xaxes(
        side="top",
        tickangle=0,
        showgrid=False,
        ticks="",
    )

    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        ticks="",
    )

    return apply_chart_theme(
        fig,
        height=max(340, 90 + len(available_strategies) * 65),
    )


# --------------------------------------------------
# HISTORICAL STRATEGY GROWTH COMPARISON
# --------------------------------------------------

def strategy_growth_comparison(
    growth: pd.DataFrame,
    initial_investment: float = 10000,
) -> go.Figure:
    """
    Compare historical portfolio growth for selected strategies.

    Growth contains cumulative growth factors starting from 1.
    Multiplying by the initial investment gives portfolio value.
    """

    fig = go.Figure()

    for strategy in growth.columns:

        portfolio_value = growth[strategy] * initial_investment

        fig.add_trace(
            go.Scatter(
                x=growth.index,
                y=portfolio_value,
                mode="lines",
                name=strategy,
                line={"width": 2},
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Date: %{x|%d %b %Y}<br>"
                    "Portfolio Value: $%{y:,.2f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title={
            "text": f"Historical Growth of ${initial_investment:,.0f}"
        },
        xaxis_title="Date",
        yaxis_title="Portfolio Value (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        hovermode="x unified",
    )

    return apply_chart_theme(fig, height=460)


# --------------------------------------------------
# INSTITUTIONAL STRATEGY COMPARISON CHARTS
# --------------------------------------------------

def strategy_return_risk_dotplot(comparison: pd.DataFrame) -> go.Figure:
    """Compare published expected return and annual risk using dot plots."""

    strategies = list(comparison.columns)

    expected_returns = (
        comparison.loc["Expected Annual Return"] * 100
    )

    annual_risks = (
        comparison.loc["Annual Portfolio Risk"] * 100
    )

    # Sort strategies by expected return.
    order = expected_returns.sort_values(ascending=True).index.tolist()

    fig = go.Figure()

    # Expected return markers.
    fig.add_trace(
        go.Scatter(
            x=expected_returns.loc[order],
            y=order,
            mode="markers",
            name="Expected return",
            marker={
                "color": GOLD,
                "size": 12,
                "symbol": "circle",
                "line": {"color": "#F5D58A", "width": 1},
            },
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Expected return: %{x:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    # Annual risk markers.
    fig.add_trace(
        go.Scatter(
            x=annual_risks.loc[order],
            y=order,
            mode="markers",
            name="Annual portfolio risk",
            marker={
                "color": "#38BDF8",
                "size": 12,
                "symbol": "diamond",
                "line": {"color": "#BAE6FD", "width": 1},
            },
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Annual risk: %{x:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title={"text": "Expected return vs annual risk"},
        xaxis_title="Annual percentage (%)",
        yaxis_title=None,
        xaxis_ticksuffix="%",
        hovermode="closest",
        legend={
            "orientation": "h",
            "y": 1.08,
            "x": 0,
        },
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=HAIRLINE,
        zeroline=False,
    )

    fig.update_yaxes(
        showgrid=False,
        categoryorder="array",
        categoryarray=order,
    )

    return apply_chart_theme(fig, height=430)



def strategy_sharpe_lollipop(comparison: pd.DataFrame) -> go.Figure:
    """Rank published Sharpe ratios using a clean horizontal lollipop chart."""

    sharpe = comparison.loc["Sharpe Ratio"].sort_values(
        ascending=True
    )

    strategies = sharpe.index.tolist()
    values = sharpe.values

    colours = [
        "#3DBE8B" if value >= 0 else "#F07178"
        for value in values
    ]

    fig = go.Figure()

    # Lollipop stems.
    for strategy, value, colour in zip(
        strategies, values, colours
    ):
        fig.add_trace(
            go.Scatter(
                x=[0, value],
                y=[strategy, strategy],
                mode="lines",
                line={
                    "color": colour,
                    "width": 3,
                },
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Put negative-value labels on the left of their markers.
    # Positive-value labels remain on the right.
    text_positions = [
        "top center" if value < 0 else "middle right"
        for value in values
    ]

    fig.add_trace(
        go.Scatter(
            x=values,
            y=strategies,
            mode="markers+text",
            marker={
                "color": colours,
                "size": 13,
                "line": {"color": "#F1F5F9", "width": 1},
            },
            text=[f"{value:.3f}" for value in values],
            textposition=text_positions,
            textfont={
                "color": INK,
                "size": 11,
            },
            cliponaxis=False,
            showlegend=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Sharpe ratio: %{x:.3f}"
                "<extra></extra>"
            ),
        )
    )

    minimum = min(float(values.min()), 0.0)
    maximum = max(float(values.max()), 0.1)

    # Add breathing room on both sides.
    x_padding = max((maximum - minimum) * 0.08, 0.04)

    fig.update_layout(
        title={
            "text": "Risk-adjusted performance ranking",
            "x": 0.02,
            "xanchor": "left",
        },
        xaxis_title="Sharpe ratio",
        yaxis_title=None,
        showlegend=False,
        margin={
            "l": 155,
            "r": 55,
            "t": 95,
            "b": 65,
        },
    )

    fig.update_xaxes(
        range=[
            minimum - x_padding,
            maximum + x_padding,
        ],
        zeroline=True,
        zerolinecolor=HAIRLINE,
        showgrid=True,
        gridcolor=HAIRLINE,
        tickfont={"size": 10},
    )

    fig.update_yaxes(
        showgrid=False,
        categoryorder="array",
        categoryarray=strategies,
        tickfont={"size": 10},
        automargin=False,
    )

    return apply_chart_theme(fig, height=430)



# --------------------------------------------------
# HISTORICAL DOWNSIDE RISK VISUALISATIONS
# --------------------------------------------------

def historical_drawdown_lollipop(metrics: pd.DataFrame) -> go.Figure:
    """Compare maximum historical drawdown across strategies."""

    drawdown = (
        metrics["Maximum Drawdown"].abs() * 100
    ).sort_values(ascending=True)

    strategies = drawdown.index.tolist()
    values = drawdown.values

    fig = go.Figure()

    # Stem connecting zero to each drawdown value.
    for strategy, value in zip(strategies, values):
        fig.add_trace(
            go.Scatter(
                x=[0, value],
                y=[strategy, strategy],
                mode="lines",
                line={"color": "#526176", "width": 2},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Drawdown markers.
    fig.add_trace(
        go.Scatter(
            x=values,
            y=strategies,
            mode="markers+text",
            marker={
                "color": "#E2B95B",
                "size": 13,
                "line": {"color": "#F5D58A", "width": 1},
            },
            text=[f"{value:.2f}%" for value in values],
            textposition="middle right",
            textfont={"color": INK, "size": 11},
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Maximum drawdown: %{x:.2f}%"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title={"text": "Maximum drawdown"},
        xaxis_title="Peak-to-trough loss (%)",
        yaxis_title=None,
        showlegend=False,
    )

    fig.update_xaxes(
        rangemode="tozero",
        showgrid=True,
        gridcolor=HAIRLINE,
        ticksuffix="%",
    )

    fig.update_yaxes(
        showgrid=False,
        categoryorder="array",
        categoryarray=strategies,
    )

    return apply_chart_theme(fig, height=410)


def historical_var_cvar_dotplot(metrics: pd.DataFrame) -> go.Figure:
    """Compare historical daily VaR and CVaR at 95% confidence."""

    var_values = (
        metrics["Historical Daily VaR (95%)"] * 100
    )

    cvar_values = (
        metrics["Historical Daily CVaR (95%)"] * 100
    )

    # Sort by CVaR, from lower to higher downside loss.
    order = cvar_values.sort_values(ascending=True).index.tolist()

    fig = go.Figure()

    # Historical VaR markers.
    fig.add_trace(
        go.Scatter(
            x=var_values.loc[order],
            y=order,
            mode="markers",
            name="Historical VaR (95%)",
            marker={
                "color": "#38BDF8",
                "size": 12,
                "symbol": "circle",
                "line": {"color": "#BAE6FD", "width": 1},
            },
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Daily VaR: %{x:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    # Historical CVaR markers.
    fig.add_trace(
        go.Scatter(
            x=cvar_values.loc[order],
            y=order,
            mode="markers",
            name="Historical CVaR (95%)",
            marker={
                "color": "#E2B95B",
                "size": 12,
                "symbol": "diamond",
                "line": {"color": "#F5D58A", "width": 1},
            },
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Daily CVaR: %{x:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title={"text": "Daily downside risk · 95% confidence"},
        xaxis_title="Historical daily loss (%)",
        yaxis_title=None,
        showlegend=True,
        hovermode="closest",
    )

    fig.update_xaxes(
        rangemode="tozero",
        showgrid=True,
        gridcolor=HAIRLINE,
        ticksuffix="%",
    )

    fig.update_yaxes(
        showgrid=False,
        categoryorder="array",
        categoryarray=order,
    )

    return apply_chart_theme(fig, height=410)
