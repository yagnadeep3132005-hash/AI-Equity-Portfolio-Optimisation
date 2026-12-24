
import streamlit as st
import pandas as pd
from pathlib import Path

from components.layout import mount_page, section
from components.sources import read_prices, read_supervised_metrics


# ==================================================
# PAGE CONFIGURATION
# ==================================================

mount_page(
    document_title="Overview · AI Equity Portfolio",
    eyebrow="AI EQUITY PORTFOLIO · PROJECT OVERVIEW",
    title="Global investment intelligence",
    lede=(
        "An AI-powered research dashboard analysing US and Indian equities, "
        "portfolio optimisation strategies and machine learning models."
    ),
    heading_icon=str(
        Path(__file__).resolve().parent
        / "assets"
        / "overview_icon.svg"
    ),
)


# ==================================================
# LOAD PROJECT DATA
# ==================================================

prices = read_prices()
ml_metrics = read_supervised_metrics()

if prices is None or prices.empty:
    st.error("No market price data is available. Please check your processed dataset.")
    st.stop()

prices = prices.sort_values("Date")

tickers = [
    column for column in prices.columns
    if column != "Date"
]

us_names = [
    ticker for ticker in tickers
    if not ticker.endswith(".NS")
]

india_names = [
    ticker for ticker in tickers
    if ticker.endswith(".NS")
]


# ==================================================
# ALGORITHM DEFINITIONS
# ==================================================

optimisation_algorithms = [
    "Minimum Variance",
    "Maximum Sharpe",
    "Hierarchical Risk Parity",
    "Genetic Algorithm",
    "Particle Swarm Optimisation",
]

supervised_algorithms = (
    ml_metrics["Algorithm"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
    if ml_metrics is not None and "Algorithm" in ml_metrics.columns
    else []
)

unsupervised_algorithms = [
    "K-Means Clustering",
    "Hierarchical Clustering",
    "Gaussian Mixture Model (GMM)",
    "Principal Component Analysis (PCA)",
]

forecasting_algorithms = [
    "ARIMA",
    "GARCH(1,1)",
    "LSTM",
    "GRU",
]

start_date = prices["Date"].min()
end_date = prices["Date"].max()


# ==================================================
# PROJECT SUMMARY
# ==================================================

section("Project at a glance")

# Six cards instead of four.
# Each card represents one major part of the project.

col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.metric(
        "Stocks analysed",
        len(tickers),
    )

with col2:
    st.metric(
        "Equity markets",
        2,
    )

with col3:
    st.metric(
        "Optimisation algorithms",
        len(optimisation_algorithms),
    )

col4, col5, col6 = st.columns(3, gap="medium")

with col4:
    st.metric(
        "Supervised ML models",
        len(supervised_algorithms),
    )

with col5:
    st.metric(
        "Unsupervised methods",
        len(unsupervised_algorithms),
    )

with col6:
    st.metric(
        "Time-series models",
        len(forecasting_algorithms),
    )

st.caption(
    f"Market data: {start_date:%d %b %Y} – {end_date:%d %b %Y} "
    "| Base currency: USD | Markets: United States and India"
)


# ==================================================
# EQUITY UNIVERSE
# ==================================================

section(
    "Equity universe",
    "Stocks included in the combined international portfolio."
)

us_col, india_col = st.columns(2, gap="large")

with us_col:
    with st.container(border=True):
        st.subheader("United States")
        st.metric("Stocks", len(us_names))
        st.divider()
        st.markdown(" · ".join(us_names))

with india_col:
    with st.container(border=True):
        st.subheader("India")
        st.metric("Stocks", len(india_names))
        st.divider()
        st.markdown(" · ".join(india_names))


# ==================================================
# LATEST STOCK PRICES
# ==================================================

stock_rows = []

for ticker in tickers:
    series = prices[["Date", ticker]].dropna()

    if series.empty:
        continue

    latest = series.iloc[-1]

    stock_rows.append({
        "Ticker": ticker,
        "Market": (
            "India" if ticker.endswith(".NS")
            else "United States"
        ),
        "Latest close (USD)": float(latest[ticker]),
        "Price date": latest["Date"],
    })

stock_table = pd.DataFrame(stock_rows)

section(
    "Latest available stock prices",
    "Most recent available closing prices in the combined USD dataset."
)

st.dataframe(
    stock_table,
    width="stretch",
    hide_index=True,
    column_config={
        "Ticker": st.column_config.TextColumn("Ticker"),
        "Market": st.column_config.TextColumn("Market"),
        "Latest close (USD)": st.column_config.NumberColumn(
            "Latest close (USD)",
            format="$%.2f",
        ),
        "Price date": st.column_config.DateColumn(
            "Price date",
            format="DD MMM YYYY",
        ),
    },
)


# ==================================================
# EXPLORATION CARD STYLING
# ==================================================

st.markdown("""
<style>

.explore-card {
    background: #05070c;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 18px;
    padding: 30px;
    margin: 16px 0;
}

.explore-title {
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 24px;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 20px;
}

.explore-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 46px;
    height: 46px;
    border-radius: 13px;
    font-size: 24px;
    font-weight: 700;
}

.blue-icon {
    background: rgba(59, 130, 246, 0.16);
    color: #60A5FA;
}

.green-icon {
    background: rgba(34, 197, 94, 0.14);
    color: #4ADE80;
}

.purple-icon {
    background: rgba(139, 92, 246, 0.16);
    color: #C4B5FD;
}

.orange-icon {
    background: rgba(249, 115, 22, 0.14);
    color: #FDBA74;
}

.explore-description {
    color: #CBD5E1;
    font-size: 15px;
    line-height: 1.8;
    margin-bottom: 22px;
}

.explore-label {
    color: #94A3B8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.algorithm-list {
    color: #E2E8F0;
    font-size: 14px;
    line-height: 2;
    margin-bottom: 18px;
}

.explore-note {
    color: #94A3B8;
    font-size: 13px;
    line-height: 1.7;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# EXPLORATION CARDS
# ==================================================

section("What would you like to explore?")


# --------------------------------------------------
# 1. PORTFOLIO OPTIMISATION
# --------------------------------------------------

portfolio_html = (
    '<div class="explore-card">'
    '<div class="explore-title">'
    '<div class="explore-icon blue-icon">↗</div>'
    'Portfolio Optimisation'
    '</div>'
    '<div class="explore-description">'
    'Build and analyse investment portfolios using different '
    'optimisation techniques. Explore how each algorithm '
    'distributes capital across US and Indian equities while '
    'balancing expected returns and portfolio risk.'
    '</div>'
    '<div class="explore-label">'
    'Available optimisation algorithms'
    '</div>'
    '<div class="algorithm-list">'
    + " · ".join(optimisation_algorithms) +
    '</div>'
    '<div class="explore-note">'
    'Run an individual strategy or select multiple strategies '
    'for a side-by-side performance comparison.'
    '</div>'
    '</div>'
)

st.markdown(portfolio_html, unsafe_allow_html=True)

st.page_link(
    "pages/1_Portfolio_Optimisation.py",
    label="Explore portfolio optimisation",
    icon=":material/arrow_forward:",
    width="content",
)


# --------------------------------------------------
# 2. SUPERVISED MACHINE LEARNING
# --------------------------------------------------

ml_algorithm_text = (
    " · ".join(supervised_algorithms)
    if supervised_algorithms
    else "No model names available yet."
)

ml_html = (
    '<div class="explore-card">'
    '<div class="explore-title">'
    '<div class="explore-icon green-icon">✳</div>'
    'Supervised Machine Learning'
    '</div>'
    '<div class="explore-description">'
    'Explore machine learning models trained on historical '
    'market data to understand how algorithms learn patterns '
    'and generate predictions for equity returns.'
    '</div>'
    '<div class="explore-label">'
    'Available supervised learning algorithms'
    '</div>'
    '<div class="algorithm-list">'
    + ml_algorithm_text +
    '</div>'
    '<div class="explore-note">'
    'Explore an individual model, examine its predictions, '
    'or compare the performance of multiple models.'
    '</div>'
    '</div>'
)

st.markdown(ml_html, unsafe_allow_html=True)

st.page_link(
    "pages/8_Supervised_Learning.py",
    label="Explore supervised machine learning",
    icon=":material/arrow_forward:",
    width="content",
)


# --------------------------------------------------
# 3. UNSUPERVISED MACHINE LEARNING
# --------------------------------------------------

unsupervised_html = (
    '<div class="explore-card">'
    '<div class="explore-title">'
    '<div class="explore-icon purple-icon">◎</div>'
    'Unsupervised Machine Learning'
    '</div>'
    '<div class="explore-description">'
    'Discover hidden patterns and relationships within equity '
    'market data using clustering and dimensionality reduction. '
    'Explore how unsupervised learning techniques group similar '
    'stocks and identify important features.'
    '</div>'
    '<div class="explore-label">'
    'Available unsupervised learning techniques'
    '</div>'
    '<div class="algorithm-list">'
    + " · ".join(unsupervised_algorithms) +
    '</div>'
    '<div class="explore-note">'
    'Explore stock clusters, compare grouping techniques, '
    'and visualise dimensionality reduction using PCA.'
    '</div>'
    '</div>'
)

st.markdown(unsupervised_html, unsafe_allow_html=True)

st.page_link(
    "pages/7_Unsupervised_Learning.py",
    label="Explore unsupervised machine learning",
    icon=":material/arrow_forward:",
    width="content",
)


# --------------------------------------------------
# 4. TIME SERIES FORECASTING
# --------------------------------------------------

forecasting_html = (
    '<div class="explore-card">'
    '<div class="explore-title">'
    '<div class="explore-icon orange-icon">⌁</div>'
    'Time Series Forecasting'
    '</div>'
    '<div class="explore-description">'
    'Analyse historical equity returns and forecast future '
    'market behaviour using statistical and deep learning '
    'time-series models.'
    '</div>'
    '<div class="explore-label">'
    'Available forecasting models'
    '</div>'
    '<div class="algorithm-list">'
    + " · ".join(forecasting_algorithms) +
    '</div>'
    '<div class="explore-note">'
    'Compare return forecasts, examine volatility predictions, '
    'and evaluate model performance across stocks.'
    '</div>'
    '</div>'
)

st.markdown(forecasting_html, unsafe_allow_html=True)

st.page_link(
    "pages/5_Forecasting.py",
    label="Explore time series forecasting",
    icon=":material/arrow_forward:",
    width="content",
)


# ==================================================
# PROJECT WORKFLOW
# ==================================================

section(
    "Project methodology",
    "From historical market data to portfolio and machine learning analysis."
)

workflow = [
    (
        "01",
        "Market data collection",
        "Collect historical US and Indian equity price data."
    ),
    (
        "02",
        "Data preprocessing",
        "Clean, align and convert market prices into USD."
    ),
    (
        "03",
        "Portfolio optimisation",
        "Apply optimisation algorithms to determine portfolio allocations."
    ),
    (
        "04",
        "Supervised learning",
        "Train predictive models using historical market data."
    ),
    (
        "05",
        "Unsupervised learning",
        "Discover stock clusters and reduce feature dimensions."
    ),
    (
        "06",
        "Time series forecasting",
        "Forecast equity returns and analyse conditional volatility."
    ),
    (
        "07",
        "Performance evaluation",
        "Evaluate portfolio risk, returns and machine learning errors."
    ),
]

for number, title, description in workflow:
    with st.container(border=True):
        left, right = st.columns([0.12, 0.88])

        with left:
            st.markdown(f"### {number}")

        with right:
            st.markdown(f"**{title}**")
            st.caption(description)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "AI Equity Portfolio Optimisation · "
    "Cross-market research using US and Indian equities · "
    "Base currency: USD"
)
