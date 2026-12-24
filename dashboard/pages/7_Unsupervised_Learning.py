
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import adjusted_rand_score

from components.layout import mount_page, section


# ==================================================
# PAGE CONFIGURATION
# ==================================================

mount_page(
    document_title="Unsupervised Learning · AI Equity Portfolio",
    eyebrow="MACHINE LEARNING · UNSUPERVISED",
    title="Unsupervised learning",
    lede=(
        "Discover hidden patterns in equity behaviour through clustering, "
        "probabilistic modelling, and dimensionality reduction."
    ),
    heading_icon=str(
        Path(__file__).resolve().parents[1]
        / "assets"
        / "unsupervised_icon.svg"
    ),
)


# ==================================================
# DATA PATHS
# ==================================================

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_csv(filename):

    path = RESULTS_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path, index_col=0)
    except Exception:
        return pd.read_csv(path)


kmeans_data = load_csv("kmeans_clustering_results.csv")
kmeans_centroids = load_csv("kmeans_cluster_centroids.csv")

hierarchical_data = load_csv("hierarchical_clustering_results.csv")
hierarchical_centroids = load_csv("hierarchical_cluster_centroids.csv")

gmm_data = load_csv("gmm_cluster_assignments.csv")
gmm_probabilities = load_csv("gmm_cluster_probabilities.csv")

pca_data = load_csv("pca_transformed_features.csv")
pca_loadings = load_csv("pca_loadings.csv")


# ==================================================
# DATA PREPARATION
# ==================================================

def prepare_cluster_data(data, cluster_column):

    if data.empty or cluster_column not in data.columns:
        return pd.DataFrame()

    required = [
        "Annual_Returns",
        "Annual_Volatility",
        cluster_column
    ]

    if not all(column in data.columns for column in required):
        return pd.DataFrame()

    result = data[required].copy()

    for column in ["Annual_Returns", "Annual_Volatility"]:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    result = result.dropna()

    result[cluster_column] = result[cluster_column].astype(str)

    return result


# ==================================================
# GMM DATA PREPARATION
# ==================================================

# GMM assignments contain Ticker and GMM_Cluster.
# Combine them with return and volatility features
# from the K-Means dataset using the ticker index.

gmm_cluster_data = pd.DataFrame()

if (
    not gmm_data.empty
    and not kmeans_data.empty
    and "GMM_Cluster" in gmm_data.columns
    and "Annual_Returns" in kmeans_data.columns
    and "Annual_Volatility" in kmeans_data.columns
):

    gmm_features = kmeans_data[
        ["Annual_Returns", "Annual_Volatility"]
    ].copy()

    gmm_assignments = gmm_data[
        ["GMM_Cluster"]
    ].copy()

    gmm_cluster_data = gmm_features.join(
        gmm_assignments,
        how="inner"
    )

    gmm_cluster_data = gmm_cluster_data.dropna()

    gmm_cluster_data["GMM_Cluster"] = (
        gmm_cluster_data["GMM_Cluster"].astype(str)
    )


# ==================================================
# AVAILABLE CLUSTER DATASETS
# ==================================================

cluster_datasets = {

    "K-Means": prepare_cluster_data(
        kmeans_data,
        "Final_Cluster"
    ),

    "Hierarchical": prepare_cluster_data(
        hierarchical_data,
        "Hierarchical_Clusters"
    ),

    "Gaussian Mixture Model": gmm_cluster_data,

}


# ==================================================
# OVERVIEW
# ==================================================

section(
    "Research overview",
    "Explore the unsupervised learning experiments completed in your notebooks."
)


available_algorithms = [
    name
    for name, data in cluster_datasets.items()
    if not data.empty
]


total_stocks = (
    len(cluster_datasets["K-Means"])
    if not cluster_datasets["K-Means"].empty
    else max(
        [len(data) for data in cluster_datasets.values()],
        default=0
    )
)


col1, col2, col3 = st.columns(3)


with col1:
    st.metric(
        "Algorithms available",
        len(available_algorithms)
    )


with col2:
    st.metric(
        "Stocks analysed",
        total_stocks
    )


with col3:
    st.metric(
        "PCA components",
        len(pca_data.columns)
        if not pca_data.empty else 0
    )


# ==================================================
# ANALYSIS MODE
# ==================================================

section("Analysis workspace")


analysis_mode = st.radio(
    "Choose analysis",
    [
        "Explore an algorithm",
        "Compare algorithms",
        "Principal component analysis"
    ],
    horizontal=True,
    key="unsupervised_analysis_mode"
)


# ==================================================
# COLOUR PALETTE
# ==================================================

CLUSTER_COLOURS = [
    "#22C55E",
    "#3B82F6",
    "#A855F7",
    "#FACC15",
    "#EF4444",
    "#06B6D4",
]


# ==================================================
# CHART STYLING
# ==================================================

def style_chart(fig, height=480):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(
            l=35,
            r=25,
            t=55,
            b=40
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="Cluster",
        hovermode="closest",
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)"
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)"
    )

    return fig


# ==================================================
# CLUSTER COLUMN MAPPING
# ==================================================

CLUSTER_COLUMNS = {
    "K-Means": "Final_Cluster",
    "Hierarchical": "Hierarchical_Clusters",
    "Gaussian Mixture Model": "GMM_Cluster",
}


# ==================================================
# EXPLORE AN ALGORITHM
# ==================================================

if analysis_mode == "Explore an algorithm":

    section("Algorithm explorer")

    selected_algorithm = st.selectbox(
        "Select clustering algorithm",
        available_algorithms,
        index=0 if available_algorithms else None,
        placeholder="Choose an algorithm"
    )

    if selected_algorithm:

        data = cluster_datasets[selected_algorithm]

        cluster_column = CLUSTER_COLUMNS[selected_algorithm]

        clusters = sorted(
            data[cluster_column].unique()
        )

        selected_clusters = st.multiselect(
            "Select clusters to display",
            clusters,
            default=clusters,
            key=f"clusters_{selected_algorithm}"
        )

        filtered_data = data[
            data[cluster_column].isin(selected_clusters)
        ]

        # ------------------------------------------
        # CLUSTER DISTRIBUTION
        # ------------------------------------------

        section("Cluster distribution")

        fig = px.scatter(
            filtered_data,
            x="Annual_Volatility",
            y="Annual_Returns",
            color=cluster_column,
            hover_name=filtered_data.index.astype(str),
            color_discrete_sequence=CLUSTER_COLOURS,
            labels={
                "Annual_Volatility": "Annual volatility (risk)",
                "Annual_Returns": "Annual returns",
            },
        )

        fig.update_traces(
            marker=dict(
                size=13,
                opacity=0.9
            )
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        # ------------------------------------------
        # CLUSTER STATISTICS
        # ------------------------------------------

        section("Cluster statistics")

        statistics = (
            filtered_data
            .groupby(cluster_column)[
                ["Annual_Returns", "Annual_Volatility"]
            ]
            .agg([
                "mean",
                "min",
                "max",
                "count"
            ])
        )

        st.dataframe(
            statistics,
            use_container_width=True
        )

        # ------------------------------------------
        # STOCK ASSIGNMENTS
        # ------------------------------------------

        section("Stock assignments")

        st.dataframe(
            filtered_data.rename_axis("Ticker"),
            use_container_width=True
        )

        # ------------------------------------------
        # GMM PROBABILITIES
        # ------------------------------------------

        if selected_algorithm == "Gaussian Mixture Model":

            section("Cluster membership probabilities")

            if not gmm_probabilities.empty:

                st.dataframe(
                    gmm_probabilities,
                    use_container_width=True
                )

            else:

                st.info(
                    "GMM probability data is unavailable."
                )


# ==================================================
# COMPARE ALGORITHMS
# ==================================================

elif analysis_mode == "Compare algorithms":

    section("Clustering algorithm comparison")

    selected_algorithms = st.multiselect(
        "Choose algorithms to compare",
        available_algorithms,
        default=[],
        key="compare_unsupervised_algorithms"
    )

    if len(selected_algorithms) < 2:

        st.info(
            "Select at least two algorithms to compare their stock assignments."
        )

    else:

        comparison_frames = []

        # ------------------------------------------
        # PREPARE ASSIGNMENTS
        # ------------------------------------------

        for algorithm in selected_algorithms:

            data = cluster_datasets[algorithm]

            cluster_column = CLUSTER_COLUMNS[algorithm]

            assignments = data[
                [cluster_column]
            ].rename(
                columns={
                    cluster_column: algorithm
                }
            )

            comparison_frames.append(assignments)

        comparison = pd.concat(
            comparison_frames,
            axis=1,
            join="inner"
        )

        # ------------------------------------------
        # CLUSTER ASSIGNMENT COMPARISON
        # ------------------------------------------

        section("Cluster assignment comparison")

        st.dataframe(
            comparison,
            use_container_width=True
        )

        # ------------------------------------------
        # ALGORITHM AGREEMENT - ARI
        # ------------------------------------------

        section(
            "Algorithm agreement",
            "Compare how consistently different algorithms group the same stocks."
        )

        agreement_results = []

        for i in range(len(selected_algorithms)):

            for j in range(i + 1, len(selected_algorithms)):

                algorithm_a = selected_algorithms[i]
                algorithm_b = selected_algorithms[j]

                common_stocks = comparison[
                    [algorithm_a, algorithm_b]
                ].dropna()

                if len(common_stocks) >= 2:

                    ari = adjusted_rand_score(
                        common_stocks[algorithm_a],
                        common_stocks[algorithm_b]
                    )

                    if ari == 1:
                        interpretation = "Perfect agreement"

                    elif ari >= 0.7:
                        interpretation = "Strong agreement"

                    elif ari >= 0.4:
                        interpretation = "Moderate agreement"

                    else:
                        interpretation = "Low agreement"

                    agreement_results.append({
                        "Algorithm pair": (
                            f"{algorithm_a} vs {algorithm_b}"
                        ),
                        "Adjusted Rand Index": round(ari, 3),
                        "Interpretation": interpretation
                    })

        agreement_df = pd.DataFrame(
            agreement_results
        )

        if not agreement_df.empty:

            st.dataframe(
                agreement_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Not enough common stock assignments to calculate ARI."
            )

        st.caption(
            "Adjusted Rand Index (ARI) measures how similarly two "
            "algorithms group stocks, ignoring arbitrary cluster numbers. "
            "A score of 1 means identical grouping. A score near 0 "
            "indicates agreement comparable to random grouping."
        )

        # ------------------------------------------
        # STOCK GROUPING COMPARISON
        # ------------------------------------------

        section("Stock grouping comparison")

        selected_ticker = st.selectbox(
            "Select stock",
            comparison.index.tolist(),
            key="unsupervised_comparison_ticker"
        )

        stock_comparison = comparison.loc[
            selected_ticker
        ]

        st.dataframe(
            stock_comparison.rename(
                "Cluster assignment"
            ).to_frame(),
            use_container_width=True
        )

        # ------------------------------------------
        # NUMBER OF STOCKS IN EACH CLUSTER
        # ------------------------------------------

        section("Number of stocks in each cluster")

        distribution_frames = []

        for algorithm in selected_algorithms:

            counts = (
                comparison[algorithm]
                .value_counts()
                .sort_index()
            )

            for cluster, count in counts.items():

                distribution_frames.append({
                    "Algorithm": algorithm,
                    "Cluster": f"Cluster {cluster}",
                    "Stocks": count
                })

        distribution = pd.DataFrame(
            distribution_frames
        )

        fig = px.bar(
            distribution,
            x="Algorithm",
            y="Stocks",
            color="Cluster",
            barmode="group",
            color_discrete_sequence=CLUSTER_COLOURS
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
            config={"displayModeBar": False}
        )


# ==================================================
# PRINCIPAL COMPONENT ANALYSIS
# ==================================================

elif analysis_mode == "Principal component analysis":

    section(
        "Principal component analysis",
        "Understand how the original stock features are represented using fewer dimensions."
    )

    if pca_data.empty:

        st.warning(
            "PCA transformed feature data is unavailable."
        )

    else:

        available_components = [
            column
            for column in pca_data.columns
            if column.startswith("PC")
        ]

        if len(available_components) >= 2:

            # --------------------------------------
            # PREPARE PCA DATA
            # --------------------------------------

            pca_plot = pca_data[
                available_components
            ].copy()

            pca_plot = pca_plot.apply(
                pd.to_numeric,
                errors="coerce"
            )

            pca_plot = pca_plot.dropna()

            pca_plot["Ticker"] = pca_plot.index.astype(str)

            # --------------------------------------
            # IDENTIFY MARKET
            # --------------------------------------

            pca_plot["Market"] = np.where(
                pca_plot["Ticker"].str.endswith(".NS"),
                "India",
                "United States"
            )

            # --------------------------------------
            # PCA SCATTER PLOT
            # --------------------------------------

            section(
                "PCA stock distribution",
                "Stocks are positioned according to their two principal component scores."
            )

            fig = px.scatter(
                pca_plot,
                x=available_components[0],
                y=available_components[1],
                color="Market",
                text="Ticker",
                hover_name="Ticker",
                hover_data={
                    "Market": True,
                    available_components[0]: ":.4f",
                    available_components[1]: ":.4f",
                },
                color_discrete_map={
                    "United States": "#EF4444",
                    "India": "#FACC15",
                },
                labels={
                    available_components[0]: (
                        "PC1 — 78.50% explained variance"
                    ),
                    available_components[1]: (
                        "PC2 — 21.50% explained variance"
                    ),
                },
            )

            fig.update_traces(
                marker=dict(
                    size=16,
                    opacity=0.95,
                    line=dict(
                        width=1.5,
                        color="#E2E8F0"
                    )
                ),
                textposition="top center",
                textfont=dict(
                    size=11,
                    color="#E2E8F0"
                )
            )

            fig.update_layout(
                height=560,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    family="Arial",
                    color="#CBD5E1"
                ),
                legend_title_text="Market",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
                hovermode="closest",
                margin=dict(
                    l=35,
                    r=30,
                    t=65,
                    b=45
                ),
            )

            fig.update_xaxes(
                showgrid=True,
                gridcolor="rgba(148,163,184,0.12)",
                zeroline=True,
                zerolinecolor="rgba(148,163,184,0.4)",
                zerolinewidth=1.5
            )

            fig.update_yaxes(
                showgrid=True,
                gridcolor="rgba(148,163,184,0.12)",
                zeroline=True,
                zerolinecolor="rgba(148,163,184,0.4)",
                zerolinewidth=1.5
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        else:

            st.warning(
                "At least two principal components are required to create the PCA scatter plot."
            )

        # ------------------------------------------
        # PCA LOADINGS
        # ------------------------------------------

        section(
            "PCA loadings",
            "Understand how each original feature contributes to the principal components."
        )

        if not pca_loadings.empty:

            loadings_display = pca_loadings.copy()

            loadings_display.index.name = "Feature"
            loadings_display = loadings_display.reset_index()

            # Ensure loading values are numeric
            for column in loadings_display.columns[1:]:
                loadings_display[column] = pd.to_numeric(
                    loadings_display[column],
                    errors="coerce"
                )

            column_settings = {
                "Feature": st.column_config.TextColumn(
                    "Original feature",
                    width="large"
                )
            }

            for column in loadings_display.columns[1:]:
                column_settings[column] = st.column_config.NumberColumn(
                    column,
                    format="%.4f",
                    width="medium"
                )

            st.dataframe(
                loadings_display,
                use_container_width=True,
                hide_index=True,
                height="content",
                column_config=column_settings
            )

            st.caption(
                "Positive and negative loading values indicate the direction "
                "of each feature's contribution to a principal component."
            )

        else:

            st.info("PCA loading data is unavailable.")

        # ------------------------------------------
        # TRANSFORMED DATA
        # ------------------------------------------

        section(
            "Transformed PCA data",
            "Principal component scores for each stock after dimensionality reduction."
        )

        if not pca_data.empty:

            transformed_display = pca_data.copy()

            # Make ticker names visible
            transformed_display.index.name = "Ticker"
            transformed_display = transformed_display.reset_index()

            # Ensure component values are numeric
            for column in available_components:
                transformed_display[column] = pd.to_numeric(
                    transformed_display[column],
                    errors="coerce"
                )

            column_settings = {
                "Ticker": st.column_config.TextColumn(
                    "Stock ticker",
                    width="medium"
                )
            }

            for column in available_components:
                column_settings[column] = st.column_config.NumberColumn(
                    column,
                    format="%.4f"
                )

            st.dataframe(
                transformed_display,
                use_container_width=True,
                hide_index=True,
                height="content",
                column_config=column_settings
            )

            st.caption(
                "Each row represents one stock. PC1 and PC2 are its "
                "coordinates in the reduced feature space."
            )

        else:

            st.info(
                "Transformed PCA data is unavailable."
            )




# ==================================================
# DATA AVAILABILITY
# ==================================================

section(
    "Data availability",
    "Status of datasets generated by your unsupervised learning experiments."
)

file_status = [
    ("K-Means results", kmeans_data),
    ("K-Means centroids", kmeans_centroids),
    ("Hierarchical results", hierarchical_data),
    ("Hierarchical centroids", hierarchical_centroids),
    ("GMM assignments", gmm_data),
    ("GMM probabilities", gmm_probabilities),
    ("PCA transformed features", pca_data),
    ("PCA loadings", pca_loadings),
]

available_count = sum(
    not frame.empty for _, frame in file_status
)

missing_count = len(file_status) - available_count

# Summary metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total datasets", len(file_status))

with col2:
    st.metric("Available datasets", available_count)

with col3:
    st.metric("Missing datasets", missing_count)

# Dataset status cards
for start in range(0, len(file_status), 4):

    columns = st.columns(4)

    for column, (dataset_name, frame) in zip(
        columns,
        file_status[start:start + 4]
    ):

        is_available = not frame.empty

        with column:

            with st.container(border=True):

                if is_available:
                    st.markdown(
                        "<span style='color:#22C55E;'>● AVAILABLE</span>",
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        "<span style='color:#EF4444;'>● MISSING</span>",
                        unsafe_allow_html=True
                    )

                st.markdown(f"**{dataset_name}**")
