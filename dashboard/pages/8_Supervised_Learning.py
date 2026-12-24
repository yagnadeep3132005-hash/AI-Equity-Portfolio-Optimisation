
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

from components.layout import mount_page, section


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

mount_page(
    document_title="Supervised Learning · AI Equity Portfolio",
    eyebrow="MACHINE LEARNING · SUPERVISED",
    title="Supervised machine learning",
    lede=(
        "Explore predictive models, understand their performance, "
        "and analyse how accurately they predict equity returns."
    ),
    page_icon=str(
        Path(__file__).resolve().parents[1]
        / "assets"
        / "supervised_icon.svg"
    ),
    heading_icon=str(
        Path(__file__).resolve().parents[1]
        / "assets"
        / "supervised_icon.svg"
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

MODELS = {
    "Linear Regression": {
        "metrics": "linear_regression_metrics.csv",
        "predictions": "linear_regression_predictions.csv",
        "color": "#FACC15",
        "description": (
            "Linear Regression estimates the relationship between "
            "input features and stock returns using a linear equation. "
            "It provides an interpretable baseline for prediction."
        ),
    },
    "Random Forest": {
        "metrics": "random_forest_metrics.csv",
        "predictions": "random_forest_predictions.csv",
        "color": "#EF4444",
        "description": (
            "Random Forest combines predictions from multiple "
            "decision trees. It can capture nonlinear relationships "
            "in financial data."
        ),
    },
    "XGBoost": {
        "metrics": "xgboost_metrics.csv",
        "predictions": "xgboost_predictions.csv",
        "color": "#3B82F6",
        "description": (
            "XGBoost builds decision trees sequentially, with each "
            "new tree attempting to improve the errors made by "
            "previous trees."
        ),
    },
    "Support Vector Regression (SVR)": {
        "metrics": "svr_metrics.csv",
        "predictions": "svr_predictions.csv",
        "color": "#A855F7",
        "description": (
            "Support Vector Regression applies Support Vector "
            "Machine principles to predict continuous values "
            "such as equity returns."
        ),
    },
}


METRICS = ["MAE", "MSE", "RMSE", "R2"]

METRIC_LABELS = {
    "MAE": "Mean Absolute Error",
    "MSE": "Mean Squared Error",
    "RMSE": "Root Mean Squared Error",
    "R2": "R² Score",
}


# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_csv(filename):

    path = RESULTS_DIR / filename

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_predictions(model_name):

    filename = MODELS[model_name]["predictions"]
    df = load_csv(filename)

    if df is None:
        return None

    required = [
        "Actual_Return",
        "Predicted_Return",
    ]

    if not all(column in df.columns for column in required):
        return None

    df = df.copy()

    for column in required:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(subset=required)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce",
        )

    return df


# ==========================================================
# CALCULATE MODEL METRICS
# ==========================================================

def calculate_metrics(df):

    actual = df["Actual_Return"].to_numpy()
    predicted = df["Predicted_Return"].to_numpy()

    if len(actual) == 0:
        return None

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    total_variation = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    if len(actual) < 2 or total_variation == 0:
        r2 = np.nan
    else:
        r2 = 1 - (
            np.sum(errors ** 2) / total_variation
        )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


# ==========================================================
# LOAD AVAILABLE MODELS
# ==========================================================

model_data = {}

for model_name in MODELS:

    predictions = load_predictions(model_name)

    if predictions is not None and not predictions.empty:

        metrics = calculate_metrics(predictions)

        if metrics is not None:

            model_data[model_name] = {
                "predictions": predictions,
                "metrics": metrics,
            }


if not model_data:
    st.error(
        "No valid supervised learning prediction files were found "
        "in the results folder. Check the prediction CSV filenames "
        "and their required columns."
    )
    st.stop()


# ==========================================================
# OVERVIEW
# ==========================================================

section(
    "Model overview",
    "Your supervised learning models and saved prediction results."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Models available",
    len(model_data),
)

col2.metric(
    "Prediction records",
    f"{sum(len(item['predictions']) for item in model_data.values()):,}",
)

col3.metric(
    "Markets",
    "US + India",
)

col4.metric(
    "Prediction target",
    "Equity returns",
)


# ==========================================================
# USER CHOICE
# ==========================================================

section(
    "Explore your machine learning models",
    "Choose how you want to analyse your supervised learning results."
)

analysis_mode = st.radio(
    "What would you like to do?",
    [
        "Explore a model",
        "Compare models",
    ],
    horizontal=True,
    key="supervised_analysis_mode",
)


# ==========================================================
# OPTION 1: EXPLORE A MODEL
# ==========================================================

if analysis_mode == "Explore a model":

    section(
        "Individual model analysis",
        "Select an algorithm to inspect its performance and predictions."
    )

    selected_model = st.selectbox(
        "Select supervised learning algorithm",
        options=list(model_data.keys()),
        index=None,
        placeholder="Choose a model to begin...",
        key="supervised_model_selection",
    )

    if selected_model is None:

        st.info(
            "Select a machine learning model above to view its "
            "evaluation metrics, predictions and analysis."
        )

    else:

        selected_predictions = model_data[
            selected_model
        ]["predictions"]

        selected_metrics = model_data[
            selected_model
        ]["metrics"]

        st.subheader(selected_model)

        st.write(
            MODELS[selected_model]["description"]
        )

        # --------------------------------------------------
        # EVALUATION METRICS
        # --------------------------------------------------

        section(
            "Model evaluation",
            "Understand the prediction errors and model performance."
        )

        metric_cols = st.columns(4)

        for col, metric in zip(metric_cols, METRICS):

            value = selected_metrics[metric]

            display_value = (
                "N/A"
                if pd.isna(value)
                else f"{value:.6f}"
            )

            col.metric(
                metric,
                display_value,
            )

        st.caption(
            "Metrics are calculated from the saved actual and "
            "predicted return values."
        )

        # --------------------------------------------------
        # STOCK SELECTION
        # --------------------------------------------------

        section(
            "Prediction analysis",
            "Select a stock and examine its actual and predicted returns."
        )

        filtered = selected_predictions.copy()

        if "Ticker" in filtered.columns:

            tickers = sorted(
                filtered["Ticker"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if tickers:

                selected_ticker = st.selectbox(
                    "Select stock",
                    tickers,
                    key=f"ticker_{selected_model}",
                )

                filtered = filtered[
                    filtered["Ticker"].astype(str) == selected_ticker
                ]

        else:

            st.info(
                "Ticker information is not available in this model's "
                "prediction file. Showing all available prediction records."
            )

        # --------------------------------------------------
        # ACTUAL VS PREDICTED LINE CHART
        # --------------------------------------------------

        st.markdown(
            "### Actual returns vs predicted returns"
        )

        if "Date" in filtered.columns:

            chart_data = filtered.dropna(
                subset=["Date"]
            ).sort_values("Date")

            if not chart_data.empty:

                chart_data = chart_data.set_index("Date")

                line_chart = go.Figure()

                line_chart.add_trace(
                    go.Scatter(
                        x=chart_data.index,
                        y=chart_data["Actual_Return"],
                        mode="lines",
                        name="Actual returns",
                        line=dict(
                            color="#EF4444",
                            width=2,
                        ),
                    )
                )

                line_chart.add_trace(
                    go.Scatter(
                        x=chart_data.index,
                        y=chart_data["Predicted_Return"],
                        mode="lines",
                        name="Predicted returns",
                        line=dict(
                            color="#3B82F6",
                            width=2,
                        ),
                    )
                )

                line_chart.update_layout(
                    height=420,
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(
                        l=20,
                        r=20,
                        t=30,
                        b=20,
                    ),
                    xaxis_title="Date",
                    yaxis_title="Equity return",
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                    ),
                    hovermode="x unified",
                )

                st.plotly_chart(
                    line_chart,
                    use_container_width=True,
                )

                st.caption(
                    "Red represents actual returns and blue represents "
                    "predicted returns."
                )

            else:

                st.warning(
                    "Valid dates are not available for this selection."
                )

        else:

            chart_data = filtered[
                ["Actual_Return", "Predicted_Return"]
            ].reset_index(drop=True)

            line_chart = go.Figure()

            line_chart.add_trace(
                go.Scatter(
                    y=chart_data["Actual_Return"],
                    mode="lines",
                    name="Actual returns",
                    line=dict(color="#EF4444", width=2),
                )
            )

            line_chart.add_trace(
                go.Scatter(
                    y=chart_data["Predicted_Return"],
                    mode="lines",
                    name="Predicted returns",
                    line=dict(color="#3B82F6", width=2),
                )
            )

            line_chart.update_layout(
                height=420,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Observation",
                yaxis_title="Equity return",
                hovermode="x unified",
            )

            st.plotly_chart(
                line_chart,
                use_container_width=True,
            )

            st.caption(
                "The horizontal axis represents observation order, "
                "not time, because dates are unavailable."
            )

        # --------------------------------------------------
        # PREDICTION RECORDS
        # --------------------------------------------------

        with st.expander("View detailed prediction records"):

            st.dataframe(
                filtered,
                width="stretch",
                hide_index=True,
            )


# ==========================================================
# OPTION 2: COMPARE MODELS
# ==========================================================

elif analysis_mode == "Compare models":

    section(
        "Supervised model comparison",
        "Choose the algorithms you want to compare. Only your selected "
        "models will appear below."
    )

    selected_models = st.multiselect(
        "Which models would you like to compare?",
        options=list(model_data.keys()),
        default=[],
        placeholder="Select at least two models...",
        key="models_to_compare",
    )

    if len(selected_models) < 2:

        st.info(
            "Select at least two models to begin the comparison."
        )
        st.stop()

    # ------------------------------------------------------
    # BUILD COMPARISON TABLE
    # ------------------------------------------------------

    comparison_rows = []

    for model_name in selected_models:

        metrics = model_data[model_name]["metrics"]

        comparison_rows.append({
            "Algorithm": model_name,
            "MAE": metrics["MAE"],
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
        })

    comparison_df = pd.DataFrame(comparison_rows)

    st.markdown("### Evaluation results")

    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        column_config={
            "MAE": st.column_config.NumberColumn(format="%.6f"),
            "MSE": st.column_config.NumberColumn(format="%.6f"),
            "RMSE": st.column_config.NumberColumn(format="%.6f"),
            "R2": st.column_config.NumberColumn(format="%.6f"),
        },
    )

    # ------------------------------------------------------
    # SELECTED METRIC COMPARISON
    # ------------------------------------------------------

    section(
        "Compare model performance",
        "Choose a metric to see how the selected algorithms compare."
    )

    selected_metric = st.selectbox(
        "Choose an evaluation metric",
        METRICS,
        index=None,
        placeholder="Select a metric to compare...",
        key="comparison_metric",
        format_func=lambda x: f"{x} — {METRIC_LABELS[x]}",
    )

    if selected_metric is None:

        st.info(
            "Select an evaluation metric to display its comparison chart."
        )

    else:

        valid_metric_df = comparison_df.dropna(
            subset=[selected_metric]
        )

        if valid_metric_df.empty:

            st.warning(
                "No valid values are available for this metric."
            )

        else:

            ascending = selected_metric != "R2"

            chart_df = valid_metric_df.sort_values(
                selected_metric,
                ascending=ascending,
            ).copy()

            best_row = chart_df.iloc[0]

            st.markdown(
                f"**Best model by {selected_metric}:** "
                f"{best_row['Algorithm']} "
                f"({best_row[selected_metric]:.6f})"
            )

            st.caption(
                "Lower values are better for MAE, MSE and RMSE. "
                "Higher values are better for R²."
            )

            # --------------------------------------------------
            # CORRECTED METRIC CHART
            # --------------------------------------------------

            metric_chart = go.Figure()

            metric_values = chart_df[selected_metric].tolist()
            metric_names = chart_df["Algorithm"].tolist()

            # Negative values get labels inside the bars.
            # Positive values get labels outside the bars.
            label_positions = [
                "inside" if value < 0 else "outside"
                for value in metric_values
            ]

            metric_chart.add_trace(
                go.Bar(
                    x=metric_values,
                    y=metric_names,
                    orientation="h",
                    marker=dict(
                        color=[
                            MODELS[name]["color"]
                            for name in metric_names
                        ],
                        line=dict(width=0),
                    ),
                    text=[
                     "" if selected_metric == "R2" and abs(value) < 0.02
                        else f"{value:.6f}"
                        for value in metric_values
                    ],
                    textposition=label_positions,
                    insidetextanchor="start",
                    cliponaxis=False,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        f"{selected_metric}: "
                        "%{x:.6f}"
                        "<extra></extra>"
                    ),
                )
            )
            # Display labels for small positive and negative R² values
            if selected_metric == "R2":

                for value, name in zip(metric_values, metric_names):

                    if abs(value) < 0.02:

                        metric_chart.add_annotation(
                            x=0.015 if value >= 0 else -0.015,
                            y=name,
                            xref="x",
                            yref="y",
                            text=f"{value:.6f}",
                            showarrow=False,
                            xanchor="left" if value >= 0 else "right",
                            font=dict(
                                color="white",
                                size=12
                            ),
            )
            min_value = min(metric_values)
            max_value = max(metric_values)

            value_range = max_value - min_value

            padding = (
                value_range * 0.12
                if value_range > 0
                else max(abs(max_value) * 0.1, 0.001)
            )

            metric_chart.update_layout(
                height=max(340, 120 + len(chart_df) * 70),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                bargap=0.35,
                xaxis_title=selected_metric,
                yaxis_title=None,
                margin=dict(
                    l=300,
                    r=100,
                    t=35,
                    b=65,
                ),
                font=dict(size=13),
            )

            metric_chart.update_xaxes(
                range=[
                    min_value - padding,
                    max_value + max(padding * 2, 0.02),
                ],
                zeroline=True,
                zerolinewidth=1,
                zerolinecolor="rgba(148,163,184,0.45)",
                showgrid=True,
                gridcolor="rgba(148,163,184,0.12)",
                automargin=True,
            )

            metric_chart.update_yaxes(
                categoryorder="array",
                categoryarray=metric_names,
                autorange="reversed",
                automargin=True,
            )

            st.plotly_chart(
                metric_chart,
                use_container_width=True,
                config={"displayModeBar": False},
            )
    # ------------------------------------------------------
    # OVERALL MODEL PERFORMANCE — WEIGHTED SCORE OUT OF 100
    # ------------------------------------------------------

    section(
        "Overall model performance",
        "A weighted comparison based on prediction errors and R²."
    )

    # Weighting:
    # MAE = 30%
    # RMSE = 30%
    # R2 = 40%

    metric_weights = {
        "MAE": 0.30,
        "RMSE": 0.30,
        "R2": 0.40,
    }

    def calculate_rank_scores(df, metric, higher_is_better=False):

        valid = df.dropna(subset=[metric]).copy()

        if valid.empty:
            return {}

        # Rank models according to the metric.
        # Rank 1 is always the best model.
        ranks = valid[metric].rank(
            ascending=not higher_is_better,
            method="average"
        )

        number_of_models = len(valid)

        # Convert ranks into scores between 0 and 100.
        if number_of_models == 1:
            scores = pd.Series(
                100.0,
                index=valid.index
            )
        else:
            scores = (
                (number_of_models - ranks)
                / (number_of_models - 1)
            ) * 100

        return dict(
            zip(valid["Algorithm"], scores)
        )

    # Calculate individual metric scores.
    mae_scores = calculate_rank_scores(
        comparison_df,
        "MAE",
        higher_is_better=False
    )

    rmse_scores = calculate_rank_scores(
        comparison_df,
        "RMSE",
        higher_is_better=False
    )

    r2_scores = calculate_rank_scores(
        comparison_df,
        "R2",
        higher_is_better=True
    )

    # Calculate weighted overall scores.
    overall_results = []

    for model_name in selected_models:

        weighted_score = 0.0
        available_weight = 0.0

        metric_score_details = {
            "MAE": mae_scores.get(model_name),
            "RMSE": rmse_scores.get(model_name),
            "R2": r2_scores.get(model_name),
        }

        for metric, weight in metric_weights.items():

            metric_score = metric_score_details[metric]

            if metric_score is not None:

                weighted_score += metric_score * weight
                available_weight += weight

        # Recalculate proportionally if a metric is unavailable.
        if available_weight > 0:

            final_score = (
                weighted_score / available_weight
            )

        else:

            final_score = np.nan

        overall_results.append({
            "Algorithm": model_name,
            "MAE Score": metric_score_details["MAE"],
            "RMSE Score": metric_score_details["RMSE"],
            "R2 Score": metric_score_details["R2"],
            "Overall Score": final_score,
        })

    overall_df = pd.DataFrame(overall_results)

    overall_df = overall_df.sort_values(
        "Overall Score",
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    overall_df.insert(
        0,
        "Rank",
        range(1, len(overall_df) + 1)
    )

    st.dataframe(
        overall_df,
        width="stretch",
        hide_index=True,
        column_config={
            "MAE Score": st.column_config.NumberColumn(
                "MAE Score",
                format="%.1f"
            ),
            "RMSE Score": st.column_config.NumberColumn(
                "RMSE Score",
                format="%.1f"
            ),
            "R2 Score": st.column_config.NumberColumn(
                "R² Score",
                format="%.1f"
            ),
            "Overall Score": st.column_config.NumberColumn(
                "Overall Score",
                format="%.1f / 100"
            ),
        }
    )

    st.caption(
        "Scoring weights: MAE 30%, RMSE 30%, R² 40%. "
        "Each metric is converted into a relative rank score "
        "from 0 to 100 before applying its weight. "
        "Tied models receive the same rank score."
    )

    # ------------------------------------------------------
    # TOP-RANKED MODEL
    # ------------------------------------------------------

    valid_overall = overall_df.dropna(
        subset=["Overall Score"]
    )

    if not valid_overall.empty:

        best_overall = valid_overall.iloc[0]

        best_name = best_overall["Algorithm"]
        best_score = best_overall["Overall Score"]

        st.success(
            f"Top-ranked model: {best_name} "
            f"with a relative score of {best_score:.1f}/100."
        )

        st.caption(
            "This is a relative model comparison score, "
            "not a prediction accuracy percentage."
        )

        # --------------------------------------------------
        # OVERALL SCORE CHART
        # --------------------------------------------------

        st.markdown("### Overall score comparison")

        score_chart = go.Figure()

        score_chart.add_trace(
            go.Bar(
                x=valid_overall["Overall Score"],
                y=valid_overall["Algorithm"],
                orientation="h",
                marker_color=[
                    MODELS[name]["color"]
                    for name in valid_overall["Algorithm"]
                ],
                text=[
                    f"{score:.1f}/100"
                    for score in valid_overall["Overall Score"]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Overall score: %{x:.1f}/100"
                    "<extra></extra>"
                ),
            )
        )

        score_chart.update_layout(
            height=max(
                280,
                100 + len(valid_overall) * 65
            ),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            xaxis_title="Overall score (out of 100)",
            yaxis_title=None,
            margin=dict(
                l=220,
                r=90,
                t=25,
                b=45,
            ),
        )

        score_chart.update_xaxes(
            range=[0, 110],
            dtick=20,
        )

        score_chart.update_yaxes(
            categoryorder="array",
            categoryarray=valid_overall[
                "Algorithm"
            ].tolist(),
            autorange="reversed",
        )

        st.plotly_chart(
            score_chart,
            use_container_width=True,
            config={"displayModeBar": False},
        )


    # ------------------------------------------------------
    # BEST RESULT BY EACH METRIC
    # ------------------------------------------------------

    section(
        "Best result by evaluation metric",
        "See which selected model performs best for each metric."
    )

    best_results = []

    for metric in METRICS:

        valid = comparison_df.dropna(
            subset=[metric]
        )

        if valid.empty:
            continue

        best_index = (
            valid[metric].idxmax()
            if metric == "R2"
            else valid[metric].idxmin()
        )

        best_row = valid.loc[best_index]

        best_results.append({
            "Metric": metric,
            "Best model": best_row["Algorithm"],
            "Value": best_row[metric],
        })

    st.dataframe(
        pd.DataFrame(best_results),
        width="stretch",
        hide_index=True,
        column_config={
            "Value": st.column_config.NumberColumn(
                format="%.6f"
            )
        },
    )


# ==========================================================
# METRIC EXPLANATIONS
# ==========================================================

section(
    "Understanding evaluation metrics",
    "Learn how to interpret the results of your supervised models."
)

with st.expander("MAE — Mean Absolute Error"):

    st.write(
        "MAE measures the average absolute difference between "
        "actual and predicted returns. A lower value indicates "
        "smaller average prediction errors."
    )

with st.expander("MSE — Mean Squared Error"):

    st.write(
        "MSE calculates the average squared difference between "
        "actual and predicted returns. Larger errors receive "
        "a greater penalty."
    )

with st.expander("RMSE — Root Mean Squared Error"):

    st.write(
        "RMSE is the square root of MSE. It expresses prediction "
        "error in the same units as the target variable."
    )

with st.expander("R² — Coefficient of Determination"):

    st.write(
        "R² measures how well the model explains variation in "
        "actual returns. A value closer to 1 is generally better. "
        "A negative value means the model performs worse than "
        "predicting the mean of the actual returns."
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "AI Equity Portfolio Optimisation · Supervised Learning"
)
