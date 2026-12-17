import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

DATA_PATH = "data/online_shoppers_intention.csv"
TARGET_COL = "Revenue"

COLOR_FALSE = "#64748B"
COLOR_TRUE = "#14B8A6"
COLOR_AMBER = "#F59E0B"
COLOR_SURFACE = "#111827"
COLOR_CANVAS = "#0B1120"
COLOR_BORDER = "#1E293B"
COLOR_TEXT = "#F1F5F9"
COLOR_MUTED = "#94A3B8"

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

INTEGER_FEATURES = {
    "Administrative",
    "Informational",
    "ProductRelated",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
}

CATEGORICAL_FEATURES = ["Month", "VisitorType", "Weekend"]

ALL_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]

DURATION_BINS = [-0.001, 0.0, 300.0, 1200.0, 3600.0, float("inf")]
DURATION_LABELS = [
    "Zero/Instant (0s)",
    "Short (1-300s)",
    "Medium (301-1200s)",
    "Long (1201-3600s)",
    "Very Long (>3600s)",
]


def inject_dark_saas_styles() -> None:
    """Apply dark SaaS dashboard typography, card surfaces, tabs, and button polish."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 0.25rem 0.35rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.28);
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8;
            font-size: 0.82rem;
            font-weight: 500;
        }
        [data-testid="stMetricValue"] {
            color: #F1F5F9;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stDataFrame"] {
            font-variant-numeric: tabular-nums;
        }
        div[data-baseweb="tab-list"] {
            gap: 0.4rem;
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.35rem;
            margin-bottom: 0.75rem;
        }
        button[data-baseweb="tab"] {
            padding: 0.45rem 0.9rem;
            border-radius: 7px;
            font-weight: 500;
            font-size: 0.88rem;
            color: #94A3B8;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        button[data-baseweb="tab"]:hover {
            color: #F1F5F9;
            background-color: #1E293B;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #F1F5F9;
            background-color: #0F766E;
            font-weight: 600;
        }
        div[data-baseweb="tab-highlight"] {
            display: none;
        }
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 8px;
            font-weight: 500;
            transition: transform 0.12s ease, border-color 0.15s ease;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            transform: translateY(-1px);
            border-color: #14B8A6;
        }
        .hero-banner {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-kicker {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #14B8A6;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            color: #94A3B8;
            margin: 0 0 0.85rem 0;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-badge {
            display: inline-block;
            background-color: #0B1120;
            border: 1px solid #1E293B;
            color: #CBD5E1;
            font-size: 0.76rem;
            font-weight: 500;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }
        .kpi-sublabel {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: -0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_dark_plotly_layout(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 400,
) -> go.Figure:
    """Apply consistent dark SaaS styling to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLOR_TEXT, size=12),
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15, color=COLOR_TEXT)),
        height=height,
        margin=dict(l=48, r=24, t=48, b=48),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#334155",
            font=dict(color=COLOR_TEXT, family="Inter, sans-serif", size=12),
        ),
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.75)",
            bordercolor=COLOR_BORDER,
            borderwidth=1,
            font=dict(size=11, color=COLOR_TEXT),
        ),
    )
    if xaxis_title:
        fig.update_xaxes(title_text=xaxis_title)
    if yaxis_title:
        fig.update_yaxes(title_text=yaxis_title)
    fig.update_xaxes(
        gridcolor=COLOR_BORDER,
        zerolinecolor=COLOR_BORDER,
        tickfont=dict(color=COLOR_MUTED, size=11),
        title_font=dict(color=COLOR_MUTED, size=12),
    )
    fig.update_yaxes(
        gridcolor=COLOR_BORDER,
        zerolinecolor=COLOR_BORDER,
        tickfont=dict(color=COLOR_MUTED, size=11),
        title_font=dict(color=COLOR_MUTED, size=12),
    )
    return fig


def _render_plotly(fig: go.Figure) -> None:
    """Render a Plotly figure with clean modebar settings."""
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )


def _select_columns_by_index(array: np.ndarray, indices: list[int]) -> np.ndarray:
    """Slice encoded feature matrix to a fixed list of column indices."""
    return array[:, indices]


def _build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer without fitting it."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


@st.cache_data
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the dataset from CSV and normalize boolean columns."""
    df = pd.read_csv(path)
    df["Weekend"] = df["Weekend"].astype(bool)
    df[TARGET_COL] = df[TARGET_COL].astype(bool)
    return df


@st.cache_resource
def train_classification_artifacts(path: str = DATA_PATH) -> dict:
    """Split data first, then fit leakage-free Random Forest pipelines and artifacts."""
    df = load_data(path)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(bool)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    full_pipeline.fit(X_train, y_train)

    y_pred = full_pipeline.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_error_rate = 1.0 - test_accuracy
    cm = confusion_matrix(y_test, y_pred, labels=[False, True])

    preprocessor = full_pipeline.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())
    importances = full_pipeline.named_steps["classifier"].feature_importances_

    importance_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": importances,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.insert(0, "Rank", np.arange(1, len(importance_df) + 1))
    importance_df["Importance (%)"] = importance_df["Importance"] * 100.0

    top_10_names = importance_df["Feature"].head(10).tolist()
    top_10_indices = [feature_names.index(name) for name in top_10_names]

    top10_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "selector",
                FunctionTransformer(
                    _select_columns_by_index,
                    kw_args={"indices": top_10_indices},
                    validate=False,
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    top10_pipeline.fit(X_train, y_train)
    top10_pred = top10_pipeline.predict(X_test)
    top10_accuracy = float(accuracy_score(y_test, top10_pred))
    top10_error_rate = 1.0 - top10_accuracy

    ohe = preprocessor.named_transformers_["cat"]
    enc_before_df = X_train[CATEGORICAL_FEATURES].head(5).copy()
    enc_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    enc_after_array = ohe.transform(enc_before_df)
    enc_after_df = pd.DataFrame(
        enc_after_array.astype(int),
        columns=enc_feature_names,
        index=enc_before_df.index,
    )

    return {
        "full_pipeline": full_pipeline,
        "top10_pipeline": top10_pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "test_accuracy": test_accuracy,
        "test_error_rate": test_error_rate,
        "cm": cm,
        "importance_df": importance_df,
        "top_10_names": top_10_names,
        "top10_accuracy": top10_accuracy,
        "top10_error_rate": top10_error_rate,
        "enc_before_df": enc_before_df,
        "enc_after_df": enc_after_df,
        "n_encoded_features": len(feature_names),
        "n_ohe_columns": len(enc_feature_names),
    }


def render_sidebar(df: pd.DataFrame, artifacts: dict) -> None:
    """Render persistent project summary and test-set metrics in the sidebar."""
    with st.sidebar:
        with st.container(border=True):
            st.subheader("Project Summary")
            st.write(
                "Random Forest classification of e-commerce user sessions to predict "
                "whether a visit ends in a completed purchase."
            )

        with st.container(border=True):
            st.subheader("Model Performance")
            st.metric("Test Accuracy", f"{artifacts['test_accuracy']:.2%}")
            st.metric("Test Error Rate", f"{artifacts['test_error_rate']:.2%}")
            st.caption(
                f"Stratified 80/20 split — train: {len(artifacts['X_train']):,}, "
                f"test: {len(artifacts['X_test']):,}."
            )

        with st.container(border=True):
            st.subheader("Dataset Info")
            st.markdown(
                f"- **Rows:** {len(df):,}\n"
                f"- **Predictive Features:** {len(ALL_FEATURES)} "
                f"({len(NUMERIC_FEATURES)} numeric, {len(CATEGORICAL_FEATURES)} categorical)\n"
                f"- **Target Variable:** `{TARGET_COL}` (`True` / `False`)"
            )


def render_header_and_kpis(df: pd.DataFrame, artifacts: dict) -> None:
    """Render the dark hero header banner and 4-column KPI strip."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-kicker">PROGRAMMING FOR DATA SCIENCE &middot; CLASSIFICATION WORKFLOW</div>
            <h1 class="hero-title">Online Shoppers Purchase Intent</h1>
            <p class="hero-subtitle">
                Session-level behavioral exploration, leakage-free preprocessing, and Random Forest
                purchase intention prediction across 12,330 e-commerce visits.
            </p>
            <div class="hero-badges">
                <span class="hero-badge">UCI Dataset</span>
                <span class="hero-badge">12,330 Sessions</span>
                <span class="hero-badge">Random Forest</span>
                <span class="hero-badge">Leakage-Free Pipeline</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Sessions", f"{len(df):,}")
            st.markdown('<div class="kpi-sublabel">Unique 1-year user visits</div>', unsafe_allow_html=True)
    with k2:
        with st.container(border=True):
            st.metric("Predictors", f"{len(ALL_FEATURES)}")
            st.markdown('<div class="kpi-sublabel">14 numeric, 3 categorical</div>', unsafe_allow_html=True)
    with k3:
        with st.container(border=True):
            st.metric("Test Accuracy", f"{artifacts['test_accuracy']:.2%}")
            st.markdown('<div class="kpi-sublabel">Held-out 20% test split</div>', unsafe_allow_html=True)
    with k4:
        with st.container(border=True):
            st.metric("Test Error Rate", f"{artifacts['test_error_rate']:.2%}")
            st.markdown('<div class="kpi-sublabel">1 - Test Accuracy</div>', unsafe_allow_html=True)


def render_tab_overview(df: pd.DataFrame) -> None:
    """Render Tab 1: Data Overview."""
    with st.container(border=True):
        st.subheader("Problem Statement & Dataset Source")
        st.markdown(
            "E-commerce platforms record thousands of browsing sessions daily, yet only a small fraction "
            "convert into completed orders. Predicting whether an active session will generate revenue "
            "helps marketing teams target promotional offers, helps conversion optimization specialists "
            "identify high-friction pages, and helps e-commerce managers forecast conversion volume."
        )
        st.markdown(
            "- **Dataset:** Online Shoppers Purchasing Intention Dataset  \n"
            "- **Source:** [UCI Machine Learning Repository (Dataset ID 468)]"
            "(https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)  \n"
            "- **Citation:** Sakar, C.O., Polat, S.O., Katircioglu, M., & Kastro, Y. (2019). "
            "Real-time prediction of online shoppers' purchasing intention using multilayer perceptron "
            "and LSTM recurrent neural networks. *Neural Computing and Applications*, 31(10), 6893-6908."
        )

    with st.container(border=True):
        st.subheader("Row Representation & Feature Groups")
        st.markdown(
            "Each row corresponds to one unique user session on an e-commerce website collected over a "
            "one-year period, with no repeat sessions from the same user. The binary target column "
            "`Revenue` indicates whether the session ended in a purchase (`True`) or not (`False`)."
        )
        col_num, col_cat = st.columns(2)
        with col_num:
            st.markdown(
                f"**Numeric Predictive Features ({len(NUMERIC_FEATURES)}):**  \n"
                + ", ".join(f"`{col}`" for col in NUMERIC_FEATURES)
            )
        with col_cat:
            st.markdown(
                f"**Categorical / Boolean Predictive Features ({len(CATEGORICAL_FEATURES)}):**  \n"
                + ", ".join(f"`{col}`" for col in CATEGORICAL_FEATURES)
            )

    with st.container(border=True):
        st.subheader("Dataset Preview (First 50 Rows)")
        st.caption(
            f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns | "
            f"Predictive features: {len(ALL_FEATURES)} | "
            f"Missing values: {int(df.isna().sum().sum())}"
        )
        st.dataframe(df.head(50), width="stretch")

    with st.container(border=True):
        col_types, col_stats = st.columns([1, 2])
        with col_types:
            st.subheader("Column Data Types")
            dtype_df = pd.DataFrame(
                {
                    "Column": df.columns,
                    "Dtype": [str(dtype) for dtype in df.dtypes],
                    "Role": [
                        "Target"
                        if col == TARGET_COL
                        else ("Categorical/Bool" if col in CATEGORICAL_FEATURES else "Numeric")
                        for col in df.columns
                    ],
                    "Unique": [int(df[col].nunique()) for col in df.columns],
                }
            )
            st.dataframe(dtype_df, width="stretch", hide_index=True)

        with col_stats:
            st.subheader("Numeric Summary Statistics")
            st.dataframe(df[NUMERIC_FEATURES].describe().T, width="stretch")

    with st.container(border=True):
        st.subheader("Target Class Distribution (Revenue)")
        counts = df[TARGET_COL].value_counts().reindex([False, True])
        pcts = counts / len(df) * 100.0
        dist_df = pd.DataFrame(
            {
                "Revenue": ["False (No Purchase)", "True (Purchase)"],
                "Count": [int(counts[False]), int(counts[True])],
                "Percentage (%)": [round(float(pcts[False]), 2), round(float(pcts[True]), 2)],
            }
        )

        c_tbl, c_plot = st.columns([1, 2])
        with c_tbl:
            st.dataframe(dist_df, width="stretch", hide_index=True)
            st.write(
                f"The target is imbalanced: {pcts[False]:.2f}% of sessions ({counts[False]:,}) "
                f"ended without a purchase, while {pcts[True]:.2f}% ({counts[True]:,}) generated revenue. "
                "Stratified splitting is therefore necessary to preserve this ratio across train and test sets."
            )
        with c_plot:
            fig = go.Figure(
                data=[
                    go.Bar(
                        y=dist_df["Revenue"],
                        x=dist_df["Count"],
                        orientation="h",
                        marker_color=[COLOR_FALSE, COLOR_TRUE],
                        text=[
                            f"{int(c):,} ({p:.1f}%)"
                            for c, p in zip(dist_df["Count"], dist_df["Percentage (%)"])
                        ],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Sessions: %{x:,}<extra></extra>",
                    )
                ]
            )
            _apply_dark_plotly_layout(
                fig,
                title="Class Distribution of Revenue",
                xaxis_title="Number of Sessions",
                yaxis_title="Session Outcome",
                height=310,
            )
            fig.update_xaxes(range=[0, max(counts.values) * 1.24])
            _render_plotly(fig)


def render_tab_visualization(df: pd.DataFrame) -> None:
    """Render Tab 2: Data Visualization with three interactive Plotly charts."""
    plot_df = df.copy()
    plot_df["Outcome"] = plot_df[TARGET_COL].map(
        {False: "No Purchase (False)", True: "Purchase (True)"}
    )
    color_map = {
        "No Purchase (False)": COLOR_FALSE,
        "Purchase (True)": COLOR_TRUE,
    }

    # 1. Scatter Plot
    with st.container(border=True):
        st.subheader("1. Scatter Plot: Numeric Feature Relationship by Revenue")
        sc_ctrl1, sc_ctrl2 = st.columns(2)
        with sc_ctrl1:
            x_var = st.selectbox(
                "X-axis numeric feature",
                NUMERIC_FEATURES,
                index=NUMERIC_FEATURES.index("BounceRates"),
                key="scatter_x",
            )
        with sc_ctrl2:
            y_var = st.selectbox(
                "Y-axis numeric feature",
                NUMERIC_FEATURES,
                index=NUMERIC_FEATURES.index("ExitRates"),
                key="scatter_y",
            )

        col_sc_plot, col_sc_text = st.columns([2, 1])
        with col_sc_plot:
            fig = px.scatter(
                plot_df,
                x=x_var,
                y=y_var,
                color="Outcome",
                color_discrete_map=color_map,
                opacity=0.65,
                hover_data={"PageValues": ":.2f", "ProductRelated": True, "Outcome": True},
            )
            fig.update_traces(marker=dict(size=6))
            _apply_dark_plotly_layout(
                fig,
                title=f"{x_var} vs. {y_var} by Revenue",
                xaxis_title=x_var,
                yaxis_title=y_var,
                height=420,
            )
            _render_plotly(fig)

        with col_sc_text:
            corr_val = df[x_var].corr(df[y_var])
            mean_x_false = df.loc[~df[TARGET_COL], x_var].mean()
            mean_x_true = df.loc[df[TARGET_COL], x_var].mean()
            mean_y_false = df.loc[~df[TARGET_COL], y_var].mean()
            mean_y_true = df.loc[df[TARGET_COL], y_var].mean()
            if x_var == "BounceRates" and y_var == "ExitRates":
                st.write(
                    f"`BounceRates` and `ExitRates` show a strong positive linear relationship "
                    f"(Pearson r = {corr_val:.3f}) because single-page bounces also count as site exits. "
                    f"Purchasing sessions cluster tightly near low values of both metrics, averaging "
                    f"{mean_x_true:.4f} bounce rate and {mean_y_true:.4f} exit rate compared to "
                    f"{mean_x_false:.4f} and {mean_y_false:.4f} for non-purchasing sessions. "
                    f"Users who leave quickly without viewing multiple pages rarely complete a checkout."
                )
            else:
                st.write(
                    f"`{x_var}` and `{y_var}` show a Pearson correlation of r = {corr_val:.3f} across "
                    f"all {len(df):,} sessions. Purchasing sessions average {mean_x_true:.3f} for `{x_var}` "
                    f"and {mean_y_true:.3f} for `{y_var}`, compared to {mean_x_false:.3f} and "
                    f"{mean_y_false:.3f} for non-purchasing sessions. Separating the two classes visually "
                    f"helps identify which feature combinations isolate buying behavior."
                )

    # 2. Histogram
    with st.container(border=True):
        st.subheader("2. Histogram: Distribution of a Numeric Feature")
        h_ctrl1, h_ctrl2 = st.columns([2, 1])
        with h_ctrl1:
            hist_var = st.selectbox(
                "Select feature for histogram",
                NUMERIC_FEATURES,
                index=NUMERIC_FEATURES.index("PageValues"),
                key="hist_var",
            )
        with h_ctrl2:
            split_hist = st.toggle(
                "Split by Revenue class",
                value=True,
                key="hist_split_toggle",
            )

        col_h_plot, col_h_text = st.columns([2, 1])
        with col_h_plot:
            if split_hist:
                fig = px.histogram(
                    plot_df,
                    x=hist_var,
                    color="Outcome",
                    color_discrete_map=color_map,
                    barmode="overlay",
                    nbins=40,
                    opacity=0.72,
                )
            else:
                fig = px.histogram(
                    plot_df,
                    x=hist_var,
                    nbins=40,
                    color_discrete_sequence=[COLOR_TRUE],
                    opacity=0.88,
                )
            _apply_dark_plotly_layout(
                fig,
                title=f"Distribution of {hist_var}",
                xaxis_title=hist_var,
                yaxis_title="Session Count",
                height=400,
            )
            _render_plotly(fig)

        with col_h_text:
            series = df[hist_var]
            zero_pct = float((series == 0).mean() * 100.0)
            skew_val = float(series.skew())
            med_val = float(series.median())
            mean_val = float(series.mean())
            max_val = float(series.max())
            if skew_val > 1.0:
                skew_label = "strongly right-skewed"
            elif skew_val > 0.5:
                skew_label = "moderately right-skewed"
            elif abs(skew_val) <= 0.5:
                skew_label = "roughly symmetric"
            else:
                skew_label = "left-skewed"

            if zero_pct >= 10.0:
                zero_note = (
                    f"Exactly {zero_pct:.1f}% of sessions equal 0, creating heavy zero-inflation "
                    "followed by a long upper tail."
                )
            elif zero_pct > 0.0:
                zero_note = f"Only {zero_pct:.1f}% of sessions equal 0."
            else:
                zero_note = (
                    "No sessions take the value 0 because this column records positive numeric codes."
                )

            st.write(
                f"`{hist_var}` is {skew_label} (skewness = {skew_val:.2f}) with a median of "
                f"{med_val:.3f}, mean of {mean_val:.3f}, and maximum of {max_val:,.2f}. "
                f"{zero_note} Because tree-based splits depend only on threshold orderings, "
                f"Random Forest handles this distribution directly without requiring log transforms."
            )

    # 3. Box Plot
    with st.container(border=True):
        st.subheader("3. Box Plot: Feature Comparison Across Revenue Classes")
        box_var = st.selectbox(
            "Select feature for box plot",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("ExitRates"),
            key="box_var",
        )

        col_b_plot, col_b_text = st.columns([2, 1])
        with col_b_plot:
            fig = px.box(
                plot_df,
                x="Outcome",
                y=box_var,
                color="Outcome",
                color_discrete_map=color_map,
                category_orders={"Outcome": ["No Purchase (False)", "Purchase (True)"]},
            )
            _apply_dark_plotly_layout(
                fig,
                title=f"{box_var} by Revenue Class",
                xaxis_title="Revenue",
                yaxis_title=box_var,
                height=400,
            )
            fig.update_layout(showlegend=False)
            _render_plotly(fig)

        with col_b_text:
            false_vals = df.loc[~df[TARGET_COL], box_var]
            true_vals = df.loc[df[TARGET_COL], box_var]
            med_f = float(false_vals.median())
            iqr_f = float(false_vals.quantile(0.75) - false_vals.quantile(0.25))
            med_t = float(true_vals.median())
            iqr_t = float(true_vals.quantile(0.75) - true_vals.quantile(0.25))
            comparison = (
                "lower than"
                if med_t < med_f
                else ("higher than" if med_t > med_f else "equal to")
            )
            st.write(
                f"For `{box_var}`, purchasing sessions (`Revenue = True`) have a median of {med_t:.4f} "
                f"(IQR = {iqr_t:.4f}), which is {comparison} the non-purchasing median of {med_f:.4f} "
                f"(IQR = {iqr_f:.4f}). Comparing both the central tendency and interquartile spread shows "
                f"how clearly `{box_var}` separates converting visits from abandoned sessions."
            )


def render_tab_preprocessing(df: pd.DataFrame, artifacts: dict) -> None:
    """Render Tab 3: Data Pre-processing with Before/After evidence and leakage notes."""
    # 1. Missing Value Inspection
    with st.container(border=True):
        st.subheader("1. Missing Value Inspection")
        missing_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing Count": [int(df[col].isna().sum()) for col in df.columns],
                "Missing (%)": [float(df[col].isna().mean() * 100.0) for col in df.columns],
                "Dtype": [str(df[col].dtype) for col in df.columns],
            }
        )
        c_m1, c_m2 = st.columns([2, 1])
        with c_m1:
            st.dataframe(missing_df, width="stretch", hide_index=True)
        with c_m2:
            st.write(
                f"All {df.shape[1]} columns across all {df.shape[0]:,} sessions contain 0 missing values "
                "(0.0%). Because there are no nulls or NaNs in the dataset, imputation is not required "
                "and no rows need to be dropped."
            )

    # 2. Correlation Analysis & Heatmap
    with st.container(border=True):
        st.subheader("2. Correlation Analysis & Heatmap")
        corr_matrix = df[NUMERIC_FEATURES].corr()
        fig = px.imshow(
            corr_matrix.round(2),
            text_auto=".2f",
            zmin=-1.0,
            zmax=1.0,
            color_continuous_scale=["#3B82F6", "#0F172A", "#14B8A6"],
            aspect="auto",
        )
        fig.update_traces(
            hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Pearson r: %{z:.3f}<extra></extra>"
        )
        _apply_dark_plotly_layout(
            fig,
            title="Pearson Correlation Matrix of Numeric Features",
            height=580,
        )
        fig.update_xaxes(tickangle=35)
        _render_plotly(fig)

        r_bounce_exit = float(corr_matrix.loc["BounceRates", "ExitRates"])
        r_prod_dur = float(corr_matrix.loc["ProductRelated", "ProductRelated_Duration"])
        r_adm_dur = float(corr_matrix.loc["Administrative", "Administrative_Duration"])
        r_info_dur = float(corr_matrix.loc["Informational", "Informational_Duration"])
        st.write(
            f"The strongest correlations occur between `BounceRates` and `ExitRates` (r = {r_bounce_exit:.2f}), "
            f"`ProductRelated` and `ProductRelated_Duration` (r = {r_prod_dur:.2f}), "
            f"`Administrative` and `Administrative_Duration` (r = {r_adm_dur:.2f}), and "
            f"`Informational` and `Informational_Duration` (r = {r_info_dur:.2f}). "
            "Page counts and total time spent on those pages move together naturally, introducing partial "
            "redundancy. Random Forest handles collinear features well without coefficient instability, "
            "though importance scores can be shared across correlated pairs."
        )

    # 3. Categorical Encoding
    with st.container(border=True):
        st.subheader("3. Categorical Encoding (OneHotEncoder)")
        st.write(
            f"The 3 non-numeric predictors (`Month`, `VisitorType`, `Weekend`) must be converted into numeric "
            f"indicators before model training. Fitting `OneHotEncoder(handle_unknown='ignore')` strictly on "
            f"`X_train` expands these 3 columns into {artifacts['n_ohe_columns']} binary columns, bringing the "
            f"total input dimension from {len(ALL_FEATURES)} to {artifacts['n_encoded_features']} features."
        )
        enc_c1, enc_c2 = st.columns([1, 2])
        with enc_c1:
            st.markdown("**Before Encoding (3 Categorical Columns)**")
            st.dataframe(artifacts["enc_before_df"], width="stretch")
        with enc_c2:
            st.markdown(
                f"**After One-Hot Encoding ({artifacts['n_ohe_columns']} Binary Columns)**"
            )
            st.dataframe(artifacts["enc_after_df"], width="stretch")

    # 4. Discretization (Binning)
    with st.container(border=True):
        st.subheader("4. Exploratory Discretization (Binning of ProductRelated_Duration)")
        binned_series = pd.cut(
            df["ProductRelated_Duration"],
            bins=DURATION_BINS,
            labels=DURATION_LABELS,
        )
        bin_summary = (
            pd.DataFrame(
                {
                    "Duration Bin": binned_series,
                    "Revenue": df[TARGET_COL],
                }
            )
            .groupby("Duration Bin", observed=False)
            .agg(
                Session_Count=("Revenue", "count"),
                Purchase_Count=("Revenue", "sum"),
            )
            .reset_index()
        )
        bin_summary["Session Share (%)"] = (
            bin_summary["Session_Count"] / len(df) * 100.0
        ).round(2)
        bin_summary["Purchase Rate (%)"] = (
            bin_summary["Purchase_Count"] / bin_summary["Session_Count"] * 100.0
        ).round(2)

        b_before, b_after = st.columns(2)
        with b_before:
            st.markdown("**Before Binning (Continuous Seconds)**")
            raw_stats = (
                df["ProductRelated_Duration"]
                .describe()[["count", "min", "25%", "50%", "75%", "max"]]
                .rename("Value (seconds)")
                .to_frame()
            )
            st.dataframe(raw_stats, width="stretch")
            st.write(
                "Note: Discretization is presented here strictly for exploratory interpretation of session "
                "engagement tiers; the continuous `ProductRelated_Duration` column is preserved without "
                "binning for the Random Forest classifier so threshold information is not lost."
            )
        with b_after:
            st.markdown("**After Binning (5 Session-Length Categories)**")
            st.dataframe(bin_summary, width="stretch", hide_index=True)
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=bin_summary["Duration Bin"].astype(str),
                        y=bin_summary["Purchase Rate (%)"],
                        marker_color=COLOR_TRUE,
                        text=[f"{v:.1f}%" for v in bin_summary["Purchase Rate (%)"]],
                        textposition="outside",
                        customdata=bin_summary[["Session_Count", "Purchase_Count"]].values,
                        hovertemplate=(
                            "<b>%{x}</b><br>"
                            "Purchase Rate: %{y:.2f}%<br>"
                            "Sessions: %{customdata[0]:,}<br>"
                            "Purchases: %{customdata[1]:,}<extra></extra>"
                        ),
                    )
                ]
            )
            _apply_dark_plotly_layout(
                fig,
                title="Purchase Rate Across ProductRelated_Duration Bins",
                xaxis_title="Session Duration Tier",
                yaxis_title="Purchase Rate (%)",
                height=340,
            )
            max_rate = float(bin_summary["Purchase Rate (%)"].max())
            fig.update_yaxes(range=[0, max_rate * 1.2])
            fig.update_xaxes(tickangle=-18)
            _render_plotly(fig)

    # 5. Scale Check & Data Leakage Prevention
    with st.container(border=True):
        st.subheader("5. Scale Check & Data Leakage Prevention")
        scale_df = df[NUMERIC_FEATURES].agg(["min", "max", "mean", "std"]).T
        scale_df.columns = ["Min", "Max", "Mean", "Std Dev"]
        st.dataframe(scale_df, width="stretch")

        st.info(
            "Scaling Decision: Numeric variables span vastly different magnitudes, such as "
            "`BounceRates` in [0.0, 0.2] versus `ProductRelated_Duration` in [0.0, 63,973.5]. "
            "Because our classifier in Tab 5 is Random Forest (a tree-based algorithm invariant to "
            "monotonic feature scaling), standardization or normalization is not required. "
            "(By contrast, distance-based algorithms like kNN would require `StandardScaler`.)"
        )
        st.info(
            "Data Leakage Prevention: The dataset is partitioned with a stratified 80/20 train/test split "
            "first. All data-dependent preprocessing (`OneHotEncoder` inside `ColumnTransformer`) is fitted "
            "strictly on `X_train` inside a scikit-learn `Pipeline`, then applied unchanged to `X_test` and "
            "Tab 6 user inputs."
        )


def render_tab_feature_importance(artifacts: dict) -> None:
    """Render Tab 4: Feature Importance & Selection."""
    importance_df = artifacts["importance_df"]
    top_15 = importance_df.head(15).iloc[::-1]

    with st.container(border=True):
        st.subheader("Training-Set Feature Importance (Random Forest)")
        col_chart, col_interp = st.columns([2, 1])
        with col_chart:
            bar_colors = [
                COLOR_TRUE if feat == importance_df.iloc[0]["Feature"] else COLOR_FALSE
                for feat in top_15["Feature"]
            ]
            fig = go.Figure(
                data=[
                    go.Bar(
                        y=top_15["Feature"],
                        x=top_15["Importance (%)"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{val:.1f}%" for val in top_15["Importance (%)"]],
                        textposition="outside",
                        customdata=top_15[["Rank", "Importance"]].values,
                        hovertemplate=(
                            "<b>%{y}</b> (Rank #%{customdata[0]})<br>"
                            "Importance: %{customdata[1]:.5f} (%{x:.2f}%)<extra></extra>"
                        ),
                    )
                ]
            )
            _apply_dark_plotly_layout(
                fig,
                title="Top 15 Feature Importances (Training Set Only)",
                xaxis_title="Gini Importance (%)",
                yaxis_title="Encoded Feature",
                height=500,
            )
            max_pct = float(top_15["Importance (%)"].max())
            fig.update_xaxes(range=[0, max_pct * 1.18])
            _render_plotly(fig)

        with col_interp:
            top5 = importance_df.head(5)
            top5_text = ", ".join(
                f"`{row['Feature']}` ({row['Importance (%)']:.1f}%)"
                for _, row in top5.iterrows()
            )
            top5_sum = float(top5["Importance (%)"].sum())
            nov_row = importance_df.loc[
                importance_df["Feature"] == "Month_Nov", "Importance (%)"
            ]
            nov_note = (
                f" Seasonal indicators such as `Month_Nov` ({float(nov_row.iloc[0]):.1f}%) "
                "also reflect higher holiday shopping conversion."
                if not nov_row.empty
                else ""
            )
            st.markdown("**Interpretation**")
            st.write(
                f"Random Forest Gini importance fits this mixed-type dataset because it evaluates "
                f"both continuous behavioral metrics and one-hot encoded categorical flags without "
                f"assuming linear relationships. Computed strictly on the training fold "
                f"(n = {len(artifacts['X_train']):,}), the top 5 predictors are {top5_text}, "
                f"accounting for {top5_sum:.1f}% of total split importance."
            )
            st.write(
                "This ranking matches the Tab 2 plots and e-commerce behavior: `PageValues` captures "
                "how often visited pages precede a transaction, while `ExitRates` and "
                "`ProductRelated_Duration` measure whether a visitor abandons early or browses product "
                f"pages in depth.{nov_note}"
            )

    with st.container(border=True):
        st.subheader("All Encoded Features Ranked by Importance")
        st.dataframe(
            importance_df.style.format({"Importance": "{:.6f}", "Importance (%)": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )

    with st.container(border=True):
        st.subheader("Feature Selection Comparison (Full Feature Set vs. Top-10 Features)")
        full_acc = artifacts["test_accuracy"]
        full_err = artifacts["test_error_rate"]
        top10_acc = artifacts["top10_accuracy"]
        top10_err = artifacts["top10_error_rate"]
        diff_pp = (top10_acc - full_acc) * 100.0

        comp_df = pd.DataFrame(
            {
                "Model Variant": [
                    f"Full Encoded Set ({artifacts['n_encoded_features']} features)",
                    "Top-10 Training-Selected Features (10 features)",
                ],
                "Test Accuracy": [f"{full_acc:.2%}", f"{top10_acc:.2%}"],
                "Test Error Rate": [f"{full_err:.2%}", f"{top10_err:.2%}"],
            }
        )
        c_comp1, c_comp2 = st.columns([1.15, 1])
        with c_comp1:
            st.dataframe(comp_df, width="stretch", hide_index=True)
            outcome_word = (
                "slightly improves"
                if diff_pp > 0.05
                else (
                    "slightly reduces"
                    if diff_pp < -0.05
                    else "maintains virtually identical"
                )
            )
            st.write(
                f"Restricting the pipeline to only the top 10 training-selected features "
                f"({', '.join(f'`{name}`' for name in artifacts['top_10_names'][:5])}, etc.) "
                f"{outcome_word} test accuracy by {diff_pp:+.2f} percentage points "
                f"({top10_acc:.2%} vs. {full_acc:.2%}). Dropping the remaining "
                f"{artifacts['n_encoded_features'] - 10} low-importance features removes minor noise, "
                "while the full model retains small seasonal and traffic signals."
            )
        with c_comp2:
            variants = ["Full Set (29 features)", "Top-10 Selected"]
            fig = go.Figure(
                data=[
                    go.Bar(
                        name="Test Accuracy (%)",
                        x=variants,
                        y=[full_acc * 100.0, top10_acc * 100.0],
                        marker_color=COLOR_TRUE,
                        text=[f"{full_acc:.2%}", f"{top10_acc:.2%}"],
                        textposition="outside",
                    ),
                    go.Bar(
                        name="Test Error Rate (%)",
                        x=variants,
                        y=[full_err * 100.0, top10_err * 100.0],
                        marker_color=COLOR_FALSE,
                        text=[f"{full_err:.2%}", f"{top10_err:.2%}"],
                        textposition="outside",
                    ),
                ]
            )
            _apply_dark_plotly_layout(
                fig,
                title="Full Feature Set vs. Top-10 Comparison",
                xaxis_title="Feature Set",
                yaxis_title="Percentage (%)",
                height=320,
            )
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, 108])
            _render_plotly(fig)


def render_tab_model(artifacts: dict) -> None:
    """Render Tab 5: Classification Model."""
    with st.container(border=True):
        st.subheader("Pipeline Architecture & Algorithm Selection")
        st.markdown(
            "- **Train/Test Split:** Stratified 80/20 split (`test_size=0.2`, `random_state=42`, `stratify=y`) "
            f"producing {len(artifacts['X_train']):,} training rows and {len(artifacts['X_test']):,} test rows.\n"
            "- **Preprocessing (`ColumnTransformer`):** `OneHotEncoder(handle_unknown='ignore')` on "
            "`Month`, `VisitorType`, and `Weekend`; `'passthrough'` on the 14 numeric columns.\n"
            "- **Classifier:** `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)` fitted "
            "strictly on `X_train` inside a single `sklearn.pipeline.Pipeline`."
        )
        st.write(
            "Random Forest was selected over kNN because this dataset combines continuous skewed metrics with "
            "categorical attributes and includes non-linear interactions (such as `PageValues` paired with low "
            "`ExitRates`). As established in Tab 3, tree splits are invariant to the wide numeric scale "
            "differences and outliers present here, whereas kNN would require explicit scaling and become "
            "sensitive to high-dimensional distance dilution after one-hot encoding. Random Forest also "
            "provides direct training-set feature importances."
        )

    cm = artifacts["cm"]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    precision_true = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_true = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    with st.container(border=True):
        st.subheader("Test-Set Performance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{artifacts['test_accuracy']:.2%}")
        m2.metric("Test Error Rate (1 - Acc)", f"{artifacts['test_error_rate']:.2%}")
        m3.metric("Precision (Revenue = True)", f"{precision_true:.2%}")
        m4.metric("Recall (Revenue = True)", f"{recall_true:.2%}")

    with st.container(border=True):
        st.subheader("Confusion Matrix (Test Set)")
        col_cm_plot, col_cm_text = st.columns([1.4, 1])
        with col_cm_plot:
            fig = px.imshow(
                cm,
                x=["Predicted: False", "Predicted: True"],
                y=["Actual: False", "Actual: True"],
                text_auto=True,
                color_continuous_scale=["#0F172A", "#0F766E", "#14B8A6"],
                aspect="auto",
            )
            fig.update_traces(
                textfont=dict(size=15, color="#F8FAFC"),
                hovertemplate="%{y} | %{x}<br>Sessions: %{z:,}<extra></extra>",
            )
            _apply_dark_plotly_layout(
                fig,
                title="Random Forest Confusion Matrix (Test Set)",
                xaxis_title="Predicted Class",
                yaxis_title="Actual Class",
                height=380,
            )
            fig.update_coloraxes(showscale=False)
            _render_plotly(fig)

        with col_cm_text:
            st.write(
                f"Out of {len(artifacts['y_test']):,} test sessions, the model correctly classifies "
                f"{tn:,} non-purchasing sessions (True Negatives) and {tp:,} purchasing sessions "
                f"(True Positives), yielding {fp:,} False Positives and {fn:,} False Negatives. "
                f"While accuracy on the majority `False` class is very high ({tn / (tn + fp):.2%}), "
                f"recall on the minority `True` class is {recall_true:.2%} with {precision_true:.2%} "
                "precision, which is a common pattern under 84.5% / 15.5% class imbalance."
            )


def _get_default_session_profile(df: pd.DataFrame) -> dict:
    """Compute realistic dataset median/mode defaults."""
    profile = {
        col: (
            int(round(df[col].median()))
            if col in INTEGER_FEATURES
            else float(round(df[col].median(), 4))
        )
        for col in NUMERIC_FEATURES
    }
    profile["Month"] = str(df["Month"].mode()[0])
    profile["VisitorType"] = str(df["VisitorType"].mode()[0])
    profile["Weekend"] = bool(df["Weekend"].mode()[0])
    return profile


def _apply_session_preset(preset_values: dict) -> None:
    """Callback to populate Tab 6 session_state keys from a preset dictionary."""
    for feat, val in preset_values.items():
        st.session_state[f"pred_{feat}"] = val


def render_tab_prediction(df: pd.DataFrame, artifacts: dict) -> None:
    """Render Tab 6: Interactive Prediction Studio with presets and Plotly gauge."""
    median_profile = _get_default_session_profile(df)

    low_intent_profile = dict(median_profile)
    low_intent_profile.update(
        {
            "Administrative": 0,
            "Administrative_Duration": 0.0,
            "Informational": 0,
            "Informational_Duration": 0.0,
            "ProductRelated": 1,
            "ProductRelated_Duration": 0.0,
            "BounceRates": 0.18,
            "ExitRates": 0.20,
            "PageValues": 0.0,
            "SpecialDay": 0.0,
            "Month": "Feb",
            "VisitorType": "Returning_Visitor",
            "Weekend": False,
        }
    )

    high_intent_profile = dict(median_profile)
    high_intent_profile.update(
        {
            "ProductRelated": 35,
            "ProductRelated_Duration": 1500.0,
            "BounceRates": 0.0,
            "ExitRates": 0.01,
            "PageValues": 42.0,
            "SpecialDay": 0.0,
            "Month": "Nov",
            "VisitorType": "Returning_Visitor",
            "Weekend": False,
        }
    )

    for feat, default_val in median_profile.items():
        st.session_state.setdefault(f"pred_{feat}", default_val)

    with st.container(border=True):
        st.subheader("Interactive Prediction Studio")
        st.write(
            "Load a preset visitor profile below or customize any of the 17 session variables, "
            "then click **Predict Purchase Intention** to run the trained Random Forest pipeline."
        )
        p1, p2, p3 = st.columns(3)
        with p1:
            st.button(
                "Quick Bounce Visitor",
                on_click=_apply_session_preset,
                args=(low_intent_profile,),
                width="stretch",
                key="preset_low",
            )
        with p2:
            st.button(
                "Typical Session (Median)",
                on_click=_apply_session_preset,
                args=(median_profile,),
                width="stretch",
                key="preset_median",
            )
        with p3:
            st.button(
                "High-Intent Buyer",
                on_click=_apply_session_preset,
                args=(high_intent_profile,),
                width="stretch",
                key="preset_high",
            )

    with st.form("prediction_form", border=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**1. Page & Browsing Activity**")
            administrative = st.number_input(
                "Administrative (pages)",
                min_value=0,
                max_value=50,
                step=1,
                key="pred_Administrative",
            )
            administrative_duration = st.number_input(
                "Administrative_Duration (sec)",
                min_value=0.0,
                max_value=5000.0,
                step=5.0,
                key="pred_Administrative_Duration",
            )
            informational = st.number_input(
                "Informational (pages)",
                min_value=0,
                max_value=50,
                step=1,
                key="pred_Informational",
            )
            informational_duration = st.number_input(
                "Informational_Duration (sec)",
                min_value=0.0,
                max_value=5000.0,
                step=5.0,
                key="pred_Informational_Duration",
            )
            product_related = st.number_input(
                "ProductRelated (pages)",
                min_value=0,
                max_value=1000,
                step=1,
                key="pred_ProductRelated",
            )
            product_related_duration = st.number_input(
                "ProductRelated_Duration (sec)",
                min_value=0.0,
                max_value=70000.0,
                step=20.0,
                key="pred_ProductRelated_Duration",
            )

        with c2:
            st.markdown("**2. Engagement & Bounce Metrics**")
            bounce_rates = st.number_input(
                "BounceRates",
                min_value=0.0,
                max_value=0.2,
                step=0.005,
                format="%.4f",
                key="pred_BounceRates",
            )
            exit_rates = st.number_input(
                "ExitRates",
                min_value=0.0,
                max_value=0.2,
                step=0.005,
                format="%.4f",
                key="pred_ExitRates",
            )
            page_values = st.number_input(
                "PageValues",
                min_value=0.0,
                max_value=500.0,
                step=1.0,
                format="%.2f",
                key="pred_PageValues",
            )
            special_day = st.selectbox(
                "SpecialDay (proximity 0.0 - 1.0)",
                options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                key="pred_SpecialDay",
            )
            month = st.selectbox(
                "Month",
                options=MONTH_ORDER,
                key="pred_Month",
            )
            weekend = st.selectbox(
                "Weekend",
                options=[False, True],
                key="pred_Weekend",
            )

        with c3:
            st.markdown("**3. Session & Visitor Context**")
            visitor_type = st.selectbox(
                "VisitorType",
                options=VISITOR_TYPES,
                key="pred_VisitorType",
            )
            operating_systems = st.number_input(
                "OperatingSystems (code 1-8)",
                min_value=1,
                max_value=8,
                step=1,
                key="pred_OperatingSystems",
            )
            browser = st.number_input(
                "Browser (code 1-13)",
                min_value=1,
                max_value=13,
                step=1,
                key="pred_Browser",
            )
            region = st.number_input(
                "Region (code 1-9)",
                min_value=1,
                max_value=9,
                step=1,
                key="pred_Region",
            )
            traffic_type = st.number_input(
                "TrafficType (code 1-20)",
                min_value=1,
                max_value=20,
                step=1,
                key="pred_TrafficType",
            )

        submitted = st.form_submit_button(
            "Predict Purchase Intention",
            type="primary",
        )

    if submitted:
        input_row = {
            "Administrative": int(administrative),
            "Administrative_Duration": float(administrative_duration),
            "Informational": int(informational),
            "Informational_Duration": float(informational_duration),
            "ProductRelated": int(product_related),
            "ProductRelated_Duration": float(product_related_duration),
            "BounceRates": float(bounce_rates),
            "ExitRates": float(exit_rates),
            "PageValues": float(page_values),
            "SpecialDay": float(special_day),
            "Month": str(month),
            "OperatingSystems": int(operating_systems),
            "Browser": int(browser),
            "Region": int(region),
            "TrafficType": int(traffic_type),
            "VisitorType": str(visitor_type),
            "Weekend": bool(weekend),
        }
        input_df = pd.DataFrame([input_row], columns=ALL_FEATURES)

        pipeline = artifacts["full_pipeline"]
        pred_class = bool(pipeline.predict(input_df)[0])
        probs = pipeline.predict_proba(input_df)[0]
        class_list = list(pipeline.classes_)
        prob_false = float(probs[class_list.index(False)])
        prob_true = float(probs[class_list.index(True)])

        with st.container(border=True):
            st.subheader("Prediction Result")
            res_left, res_right = st.columns([1.15, 1.5])
            with res_left:
                gauge_color = COLOR_TRUE if pred_class else COLOR_AMBER
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob_true * 100.0,
                        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34}},
                        title={"text": "Purchase Probability", "font": {"size": 14, "color": COLOR_MUTED}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": COLOR_MUTED},
                            "bar": {"color": gauge_color},
                            "bgcolor": "#0B1120",
                            "borderwidth": 1,
                            "bordercolor": COLOR_BORDER,
                            "steps": [
                                {"range": [0, 50], "color": "rgba(100, 116, 139, 0.16)"},
                                {"range": [50, 100], "color": "rgba(20, 184, 166, 0.14)"},
                            ],
                            "threshold": {
                                "line": {"color": "#F1F5F9", "width": 2},
                                "thickness": 0.75,
                                "value": 50,
                            },
                        },
                    )
                )
                _apply_dark_plotly_layout(fig, height=265)
                fig.update_layout(margin=dict(l=24, r=24, t=42, b=12))
                _render_plotly(fig)

            with res_right:
                if pred_class:
                    st.success("Predicted Outcome: Purchase Likely (Revenue = True)")
                else:
                    st.info("Predicted Outcome: No Purchase (Revenue = False)")

                p_col1, p_col2 = st.columns(2)
                p_col1.metric("P(Purchase)", f"{prob_true:.2%}")
                p_col2.metric("P(No Purchase)", f"{prob_false:.2%}")

                with st.container(border=True):
                    st.markdown("**Model Reliability Reference (Held-Out Test Set)**")
                    rel1, rel2 = st.columns(2)
                    rel1.metric("Model Test Accuracy", f"{artifacts['test_accuracy']:.2%}")
                    rel2.metric("Model Test Error Rate", f"{artifacts['test_error_rate']:.2%}")


def main() -> None:
    st.set_page_config(
        page_title="Online Shoppers Purchasing Intention",
        layout="wide",
    )
    inject_dark_saas_styles()

    df = load_data(DATA_PATH)
    artifacts = train_classification_artifacts(DATA_PATH)

    render_sidebar(df, artifacts)
    render_header_and_kpis(df, artifacts)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "Data Overview",
            "Data Visualization",
            "Data Pre-processing",
            "Feature Importance & Selection",
            "Classification Model",
            "Make a Prediction",
        ]
    )

    with tab1:
        render_tab_overview(df)
    with tab2:
        render_tab_visualization(df)
    with tab3:
        render_tab_preprocessing(df, artifacts)
    with tab4:
        render_tab_feature_importance(artifacts)
    with tab5:
        render_tab_model(artifacts)
    with tab6:
        render_tab_prediction(df, artifacts)


if __name__ == "__main__":
    main()
