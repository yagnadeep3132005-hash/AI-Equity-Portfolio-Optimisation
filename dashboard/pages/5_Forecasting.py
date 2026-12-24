
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from components.layout import mount_page, section


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

mount_page(
    document_title="Forecasting · Equity desk",
    eyebrow="RESEARCH · TIME-SERIES FORECASTING",
    title="Time-series forecasting",
    lede=(
        "Analyse historical return and volatility forecasts across "
        "ARIMA, LSTM, GRU and GARCH models for US and Indian equities."
    ),
    heading_icon=str(
            Path(__file__).resolve().parent.parent
            / "assets"
            / "forecasting_icon.svg"
        ),
)


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

RETURN_MODELS = {
    "ARIMA": {
        "prefix": "arima",
        "color": "#D6AD62",
        "description": (
            "ARIMA uses historical return observations and "
            "autoregressive and moving-average relationships "
            "to forecast future returns."
        ),
    },
    "LSTM": {
        "prefix": "lstm",
        "color": "#3B82F6",
        "description": (
            "Long Short-Term Memory is a recurrent neural network "
            "designed to learn patterns across sequential observations."
        ),
    },
    "GRU": {
        "prefix": "gru",
        "color": "#34D399",
        "description": (
            "Gated Recurrent Unit is a recurrent neural network "
            "that learns sequential patterns using update and reset gates."
        ),
    },
}

MODEL_COLORS = {
    "ARIMA": "#D6AD62",
    "LSTM": "#3B82F6",
    "GRU": "#34D399",
}


# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data
def load_csv(path_string):

    path = Path(path_string)

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_return_predictions(model_name):

    prefix = RETURN_MODELS[model_name]["prefix"]

    files = sorted(
        RESULTS_DIR.glob(f"{prefix}_*_predictions.csv")
    )

    frames = []

    for file in files:

        df = load_csv(str(file))

        if df is None:
            continue

        required = [
            "Date",
            "Ticker",
            "Actual_Return",
            "Predicted_Return",
        ]

        if not all(col in df.columns for col in required):
            continue

        df = df.copy()

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce",
        )

        for col in ["Actual_Return", "Predicted_Return"]:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

        df = df.dropna(
            subset=[
                "Date",
                "Ticker",
                "Actual_Return",
                "Predicted_Return",
            ]
        )

        if not df.empty:
            frames.append(df)

    if not frames:
        return None

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["Ticker", "Date"])
        .reset_index(drop=True)
    )


def load_garch_predictions():

    files = sorted(
        RESULTS_DIR.glob("garch_*_predictions.csv")
    )

    frames = []

    for file in files:

        df = load_csv(str(file))

        if df is None:
            continue

        required = [
            "Date",
            "Ticker",
            "Actual_Volatility_Proxy",
            "Predicted_Volatility",
        ]

        if not all(col in df.columns for col in required):
            continue

        df = df.copy()

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce",
        )

        for col in [
            "Actual_Volatility_Proxy",
            "Predicted_Volatility",
        ]:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

        df = df.dropna(subset=required)

        if not df.empty:
            frames.append(df)

    if not frames:
        return None

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["Ticker", "Date"])
        .reset_index(drop=True)
    )


# ==========================================================
# METRIC CALCULATION
# ==========================================================

def calculate_metrics(df, actual_col, predicted_col):

    actual = df[actual_col].to_numpy(dtype=float)
    predicted = df[predicted_col].to_numpy(dtype=float)

    if len(actual) == 0:
        return None

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)

    if len(actual) < 2 or np.var(actual) == 0:
        r2 = np.nan
    else:
        r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


# ==========================================================
# LOAD RETURN FORECASTING MODELS
# ==========================================================

return_data = {}

for model_name in RETURN_MODELS:

    predictions = load_return_predictions(model_name)

    if predictions is not None and not predictions.empty:

        return_data[model_name] = predictions


garch_data = load_garch_predictions()


# ==========================================================
# LOAD SAVED COMPARISON RESULTS
# ==========================================================

return_comparison = load_csv(
    str(RESULTS_DIR / "return_forecasting_comparison.csv")
)

garch_comparison = load_csv(
    str(RESULTS_DIR / "garch_all_stocks_comparison.csv")
)


# ==========================================================
# CHECK DATA AVAILABILITY
# ==========================================================

if not return_data and (
    garch_data is None or garch_data.empty
):

    st.error(
        "No valid time-series forecasting prediction files "
        "were found in the results folder. Check the saved "
        "ARIMA, LSTM, GRU and GARCH prediction files."
    )

    st.stop()


# ==========================================================
# OVERVIEW
# ==========================================================

section(
    "Forecasting overview",
    "Saved time-series forecasting results across your equity universe."
)

available_return_models = len(return_data)

available_tickers = set()

for df in return_data.values():
    available_tickers.update(
        df["Ticker"].dropna().astype(str).unique()
    )

if garch_data is not None:
    available_tickers.update(
        garch_data["Ticker"].dropna().astype(str).unique()
    )

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Return models available",
    available_return_models,
)

col2.metric(
    "GARCH status",
    "Available" if garch_data is not None else "Unavailable",
)

col3.metric(
    "Stocks covered",
    len(available_tickers),
)

col4.metric(
    "Markets",
    "US + India",
)


# ==========================================================
# FORECASTING MODEL SELECTOR
# ==========================================================

section(
    "Explore forecasting models",
    "Select a model to inspect its predictions and performance."
)

available_options = list(return_data.keys())

if garch_data is not None and not garch_data.empty:
    available_options.append("GARCH")

selected_model = st.selectbox(
    "Select forecasting model",
    options=available_options,
    key="time_series_model",
)


# ==========================================================
# RETURN FORECASTING — ARIMA / LSTM / GRU
# ==========================================================

if selected_model in RETURN_MODELS:

    predictions = return_data[selected_model]

    st.markdown(f"### {selected_model}")

    st.write(
        RETURN_MODELS[selected_model]["description"]
    )

    section(
        "Stock-level forecast analysis",
        "Inspect actual and predicted daily returns for an individual stock."
    )

    tickers = sorted(
        predictions["Ticker"].astype(str).unique().tolist()
    )

    selected_ticker = st.selectbox(
        "Select stock",
        options=tickers,
        key=f"forecast_ticker_{selected_model}",
    )

    filtered = predictions[
        predictions["Ticker"].astype(str) == selected_ticker
    ].copy()

    filtered = filtered.sort_values("Date")

    # ------------------------------------------------------
    # METRICS
    # ------------------------------------------------------

    metrics = calculate_metrics(
        filtered,
        "Actual_Return",
        "Predicted_Return",
    )

    section(
        "Forecast evaluation",
        "Evaluation metrics calculated from the saved test predictions."
    )

    metric_cols = st.columns(4)

    for col, metric in zip(
        metric_cols,
        ["MAE", "MSE", "RMSE", "R2"],
    ):

        value = metrics[metric]

        display_value = (
            "N/A"
            if pd.isna(value)
            else f"{value:.6f}"
        )

        col.metric(
            metric,
            display_value,
        )

    # ------------------------------------------------------
    # ACTUAL VS PREDICTED
    # ------------------------------------------------------

    section(
        "Actual vs predicted returns",
        "Compare the model's forecast with the observed test-period returns."
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=filtered["Date"],
            y=filtered["Actual_Return"],
            mode="lines",
            name="Actual returns",
            line=dict(
                color="#E87979",
                width=2,
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=filtered["Date"],
            y=filtered["Predicted_Return"],
            mode="lines",
            name="Predicted returns",
            line=dict(
                color=MODEL_COLORS[selected_model],
                width=2,
            ),
        )
    )

    fig.update_layout(
        height=430,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(
            l=20,
            r=20,
            t=35,
            b=20,
        ),
        xaxis_title="Date",
        yaxis_title="Daily return",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    fig.update_yaxes(
        tickformat=".2%",
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=True,
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False},
    )

    st.caption(
        "The chart shows daily returns in decimal units. "
        "The test period follows the chronological training/test split."
    )

    # ------------------------------------------------------
    # ERROR DISTRIBUTION
    # ------------------------------------------------------

    section(
        "Prediction error distribution",
        "Understand how far the forecasts deviate from actual returns."
    )

    error_df = filtered.copy()

    error_df["Forecast_Error"] = (
        error_df["Actual_Return"]
        - error_df["Predicted_Return"]
    )

    error_fig = go.Figure()

    error_fig.add_trace(
        go.Histogram(
            x=error_df["Forecast_Error"],
            nbinsx=35,
            marker_color=MODEL_COLORS[selected_model],
            opacity=0.85,
            name="Forecast error",
        )
    )

    error_fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#D6AD62",
        line_width=1.5,
    )

    error_fig.update_layout(
        height=340,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Actual return − predicted return",
        yaxis_title="Number of observations",
        showlegend=False,
    )

    st.plotly_chart(
        error_fig,
        width="stretch",
        config={"displayModeBar": False},
    )

    # ------------------------------------------------------
    # PREDICTION RECORDS
    # ------------------------------------------------------

    with st.expander("View detailed prediction records"):

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
        )


# ==========================================================
# GARCH VOLATILITY FORECASTING
# ==========================================================

elif selected_model == "GARCH":

    st.markdown("### GARCH(1,1)")

    st.write(
        "GARCH models conditional variance and forecasts "
        "future volatility using historical return information."
    )

    section(
        "Volatility forecast analysis",
        "Compare predicted volatility with the absolute-return volatility proxy."
    )

    tickers = sorted(
        garch_data["Ticker"].astype(str).unique().tolist()
    )

    selected_ticker = st.selectbox(
        "Select stock",
        options=tickers,
        key="garch_ticker",
    )

    filtered = garch_data[
        garch_data["Ticker"].astype(str) == selected_ticker
    ].copy()

    filtered = filtered.sort_values("Date")

    # ------------------------------------------------------
    # GARCH METRICS
    # ------------------------------------------------------

    metrics = calculate_metrics(
        filtered,
        "Actual_Volatility_Proxy",
        "Predicted_Volatility",
    )

    section(
        "Volatility forecast evaluation",
        "Errors are calculated against the absolute-return volatility proxy."
    )

    metric_cols = st.columns(4)

    for col, metric in zip(
        metric_cols,
        ["MAE", "MSE", "RMSE", "R2"],
    ):

        value = metrics[metric]

        display_value = (
            "N/A"
            if pd.isna(value)
            else f"{value:.5f}"
        )

        col.metric(
            metric,
            display_value,
        )

    # ------------------------------------------------------
    # VOLATILITY CHART
    # ------------------------------------------------------

    section(
        "Actual vs predicted volatility",
        "GARCH rolling one-step-ahead volatility forecasts."
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=filtered["Date"],
            y=filtered["Actual_Volatility_Proxy"],
            mode="lines",
            name="Actual volatility proxy",
            line=dict(
                color="#E87979",
                width=2,
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=filtered["Date"],
            y=filtered["Predicted_Volatility"],
            mode="lines",
            name="Predicted volatility",
            line=dict(
                color="#D6AD62",
                width=2,
            ),
        )
    )

    fig.update_layout(
        height=430,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=35, b=20),
        xaxis_title="Date",
        yaxis_title="Daily volatility (%)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False},
    )

    st.caption(
        "GARCH values are in percentage-point units because "
        "the notebook multiplies returns by 100. The actual "
        "volatility proxy is the absolute daily return, not "
        "directly observed market volatility."
    )

    with st.expander("View detailed GARCH prediction records"):

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
        )


# ==========================================================
# RETURN MODEL COMPARISON
# ==========================================================

section(
    "Return forecasting model comparison",
    "Compare ARIMA, LSTM and GRU using their saved per-stock evaluation results."
)

if (
    return_comparison is not None
    and not return_comparison.empty
):

    comparison = return_comparison.copy()

    comparison_tickers = sorted(
        comparison["Ticker"].dropna().astype(str).unique()
    )

    selected_comparison_ticker = st.selectbox(
        "Select stock for model comparison",
        options=comparison_tickers,
        key="return_comparison_ticker",
    )

    ticker_row = comparison[
        comparison["Ticker"].astype(str)
        == selected_comparison_ticker
    ]

    metric_rows = []

    for model_name in ["ARIMA", "LSTM", "GRU"]:

        row = {
            "Model": model_name,
        }

        for metric in ["MAE", "MSE", "RMSE", "R2"]:

            column = f"{model_name}_{metric}"

            if column in ticker_row.columns:

                value = ticker_row.iloc[0][column]

                row[metric] = value

        metric_rows.append(row)

    comparison_df = pd.DataFrame(metric_rows)

    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "MAE": st.column_config.NumberColumn("MAE", format="%.6f"),
            "MSE": st.column_config.NumberColumn("MSE", format="%.6f"),
            "RMSE": st.column_config.NumberColumn("RMSE", format="%.6f"),
            "R2": st.column_config.NumberColumn("R²", format="%.4f"),
        },
    )

    section(
        "RMSE comparison",
        "Lower RMSE indicates smaller prediction errors."
    )

    valid_rmse = comparison_df.dropna(
        subset=["RMSE"]
    )

    if not valid_rmse.empty:

        rmse_fig = go.Figure()

        rmse_fig.add_trace(
            go.Bar(
                x=valid_rmse["Model"],
                y=valid_rmse["RMSE"],
                marker_color=[
                    MODEL_COLORS[name]
                    for name in valid_rmse["Model"]
                ],
                text=[
                    f"{value:.5f}"
                    for value in valid_rmse["RMSE"]
                ],
                textposition="outside",
                cliponaxis=False,
            )
        )

        rmse_fig.update_layout(
            height=340,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=30, t=35, b=20),
            xaxis_title=None,
            yaxis_title="RMSE",
            showlegend=False,
        )

        st.plotly_chart(
            rmse_fig,
            width="stretch",
            config={"displayModeBar": False},
        )

else:

    st.info(
        "The consolidated return_forecasting_comparison.csv "
        "file is not available. Individual model analysis remains available."
    )


# ==========================================================
# METHODOLOGY
# ==========================================================

with st.expander("Forecasting methodology and interpretation"):

    st.markdown(
        """
        **ARIMA**
        - Uses autoregressive and moving-average components.
        - Candidate configurations are selected using AIC.
        - Stationarity is assessed using the Augmented Dickey-Fuller test.
        - Uses chronological 80:20 training and testing.

        **LSTM**
        - Uses 30-trading-day input sequences.
        - Separate model trained for each stock.
        - Uses chronological training and testing.
        - Scaling is fitted on training data only.

        **GRU**
        - Uses the same 30-day sequence methodology as LSTM.
        - Separate model trained for each stock.
        - Uses chronological training and testing.

        **GARCH(1,1)**
        - Forecasts conditional volatility, not equity returns.
        - Uses rolling one-step-ahead forecasts.
        - Evaluated against an absolute-return volatility proxy.

        **Evaluation**
        - MAE, MSE and RMSE measure prediction errors.
        - R² measures explained variation and can be negative.
        - Negative or near-zero R² values are retained as genuine results.
        - Return forecasting metrics and GARCH volatility metrics
          are not directly comparable because they measure different targets.
        """
    )

st.caption(
    "Source: saved forecasting prediction and comparison CSV files "
    "generated by notebooks/06_time_series_forecasting.ipynb. "
    "The dashboard does not retrain forecasting models."
)
