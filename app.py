import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

DATA_PATH = "data/online_shoppers_intention.csv"
TARGET_COL = "Revenue"

COLOR_FALSE = "#94A3B8"
COLOR_TRUE = "#0F766E"
COLOR_SLATE_DARK = "#334155"
COLOR_SLATE_MID = "#64748B"
COLOR_TEXT = "#0F172A"
COLOR_MUTED = "#475569"
COLOR_GRID = "#E2E8F0"
COLOR_SPINE = "#CBD5E1"
FIG_DPI = 140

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


def inject_editorial_styles() -> None:
    """Apply subtle editorial typography, card borders, and tab styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-color: #E2E8F0;
            border-radius: 10px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
            font-size: 0.85rem;
            font-weight: 500;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A;
            font-weight: 600;
        }
        div[data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.25rem;
        }
        button[data-baseweb="tab"] {
            padding: 0.5rem 0.9rem;
            border-radius: 6px 6px 0 0;
            font-weight: 500;
            color: #475569;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0F766E;
            font-weight: 600;
        }
        div[data-baseweb="tab-highlight"] {
            background-color: #0F766E;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_axes(
    ax: plt.Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    grid_axis: str = "y",
) -> None:
    """Apply cohesive light editorial chart styling to Matplotlib axes."""
    ax.figure.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_title(
        title,
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        color=COLOR_TEXT,
        pad=12,
    )
    ax.set_xlabel(xlabel, fontsize=9.5, color=COLOR_MUTED, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=9.5, color=COLOR_MUTED, labelpad=6)
    if grid_axis:
        ax.grid(
            axis=grid_axis,
            linestyle="--",
            linewidth=0.7,
            color=COLOR_GRID,
            alpha=0.9,
        )
        ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_SPINE)
    ax.spines["bottom"].set_color(COLOR_SPINE)
    ax.tick_params(colors=COLOR_SLATE_DARK, labelsize=9)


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
    """Render the page title block and 4-card KPI summary strip."""
    st.title("Online Shoppers Purchasing Intention")
    st.caption(
        "Exploratory analysis, leakage-free preprocessing, and Random Forest purchase "
        "classification across 12,330 e-commerce browsing sessions."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Sessions Analyzed", f"{len(df):,}")
    with k2:
        with st.container(border=True):
            st.metric("Predictive Features", f"{len(ALL_FEATURES)}")
    with k3:
        with st.container(border=True):
            st.metric("Test Accuracy", f"{artifacts['test_accuracy']:.2%}")
    with k4:
        with st.container(border=True):
            st.metric("Test Error Rate", f"{artifacts['test_error_rate']:.2%}")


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
            fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=FIG_DPI)
            bars = ax.bar(
                ["False (No Purchase)", "True (Purchase)"],
                [int(counts[False]), int(counts[True])],
                color=[COLOR_FALSE, COLOR_TRUE],
                width=0.52,
            )
            _style_axes(
                ax,
                title="Class Distribution of Revenue",
                xlabel="Session Outcome",
                ylabel="Number of Sessions",
                grid_axis="y",
            )
            for bar, cnt, pct in zip(bars, counts.values, pcts.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 180,
                    f"{int(cnt):,} ({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=COLOR_TEXT,
                    fontweight="medium",
                )
            ax.set_ylim(0, max(counts.values) * 1.16)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


def render_tab_visualization(df: pd.DataFrame) -> None:
    """Render Tab 2: Data Visualization with three interactive plots."""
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
            fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=FIG_DPI)
            for rev_val, label, color, alpha in [
                (False, "No Purchase (False)", COLOR_FALSE, 0.38),
                (True, "Purchase (True)", COLOR_TRUE, 0.55),
            ]:
                subset = df[df[TARGET_COL] == rev_val]
                ax.scatter(
                    subset[x_var],
                    subset[y_var],
                    alpha=alpha,
                    s=16,
                    label=label,
                    color=color,
                    edgecolors="none",
                )
            _style_axes(
                ax,
                title=f"{x_var} vs. {y_var} Colored by Revenue",
                xlabel=x_var,
                ylabel=y_var,
                grid_axis="both",
            )
            ax.legend(title="Revenue", frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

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
        hist_var = st.selectbox(
            "Select feature for histogram",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("PageValues"),
            key="hist_var",
        )

        col_h_plot, col_h_text = st.columns([2, 1])
        with col_h_plot:
            fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=FIG_DPI)
            ax.hist(
                df[hist_var],
                bins=40,
                color=COLOR_TRUE,
                edgecolor="#FFFFFF",
                alpha=0.85,
            )
            _style_axes(
                ax,
                title=f"Distribution of {hist_var}",
                xlabel=hist_var,
                ylabel="Session Count",
                grid_axis="y",
            )
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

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
            fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=FIG_DPI)
            false_vals = df.loc[~df[TARGET_COL], box_var]
            true_vals = df.loc[df[TARGET_COL], box_var]
            sns.boxplot(
                data=df,
                x=TARGET_COL,
                y=box_var,
                hue=TARGET_COL,
                palette={False: COLOR_FALSE, True: COLOR_TRUE},
                legend=False,
                width=0.45,
                flierprops={"marker": "o", "markersize": 3, "alpha": 0.35},
                ax=ax,
            )
            _style_axes(
                ax,
                title=f"{box_var} by Revenue Class",
                xlabel="Revenue",
                ylabel=box_var,
                grid_axis="y",
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["False (No Purchase)", "True (Purchase)"])
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_b_text:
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
        corr_cmap = sns.diverging_palette(220, 175, s=75, l=42, as_cmap=True)
        fig, ax = plt.subplots(figsize=(12, 8.5), dpi=FIG_DPI)
        fig.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap=corr_cmap,
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            linewidths=0.6,
            linecolor="#FFFFFF",
            annot_kws={"size": 8},
            ax=ax,
        )
        ax.set_title(
            "Pearson Correlation Matrix of Numeric Features",
            loc="left",
            fontsize=12,
            fontweight="bold",
            color=COLOR_TEXT,
            pad=12,
        )
        ax.tick_params(axis="x", rotation=45, labelsize=9, colors=COLOR_SLATE_DARK)
        plt.setp(ax.get_xticklabels(), ha="right")
        ax.tick_params(axis="y", rotation=0, labelsize=9, colors=COLOR_SLATE_DARK)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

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
            fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=FIG_DPI)
            bars = ax.bar(
                bin_summary["Duration Bin"].astype(str),
                bin_summary["Purchase Rate (%)"],
                color=COLOR_TRUE,
                width=0.55,
            )
            _style_axes(
                ax,
                title="Purchase Rate Across ProductRelated_Duration Bins",
                xlabel="Session Duration Tier",
                ylabel="Purchase Rate (%)",
                grid_axis="y",
            )
            ax.tick_params(axis="x", rotation=25, labelsize=8.5)
            plt.setp(ax.get_xticklabels(), ha="right")
            max_rate = float(bin_summary["Purchase Rate (%)"].max())
            ax.set_ylim(0, max_rate * 1.18)
            for bar, val in zip(bars, bin_summary["Purchase Rate (%)"]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max_rate * 0.025,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=COLOR_TEXT,
                )
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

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
            fig, ax = plt.subplots(figsize=(8.2, 5.5), dpi=FIG_DPI)
            bar_colors = [
                COLOR_TRUE if feat == importance_df.iloc[0]["Feature"] else COLOR_SLATE_MID
                for feat in top_15["Feature"]
            ]
            bars = ax.barh(top_15["Feature"], top_15["Importance"], color=bar_colors)
            _style_axes(
                ax,
                title="Top 15 Random Forest Feature Importances (Training Set Only)",
                xlabel="Mean Decrease in Impurity (Gini Importance)",
                ylabel="Encoded Feature",
                grid_axis="x",
            )
            max_imp = float(top_15["Importance"].max())
            ax.set_xlim(0, max_imp * 1.18)
            for bar, val in zip(bars, top_15["Importance"]):
                ax.text(
                    bar.get_width() + max_imp * 0.015,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{val * 100:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color=COLOR_TEXT,
                )
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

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
        c_comp1, c_comp2 = st.columns([1, 1])
        with c_comp1:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        with c_comp2:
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
            cm_cmap = sns.light_palette(COLOR_TRUE, as_cmap=True)
            fig, ax = plt.subplots(figsize=(5.6, 4.3), dpi=FIG_DPI)
            fig.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=cm_cmap,
                cbar=False,
                linewidths=1.0,
                linecolor="#FFFFFF",
                annot_kws={"size": 12, "weight": "bold"},
                xticklabels=["Predicted: False", "Predicted: True"],
                yticklabels=["Actual: False", "Actual: True"],
                ax=ax,
            )
            ax.set_title(
                "Random Forest Confusion Matrix (Test Set)",
                loc="left",
                fontsize=11.5,
                fontweight="bold",
                color=COLOR_TEXT,
                pad=12,
            )
            ax.set_xlabel("Predicted Class", fontsize=9.5, color=COLOR_MUTED, labelpad=6)
            ax.set_ylabel("Actual Class", fontsize=9.5, color=COLOR_MUTED, labelpad=6)
            ax.tick_params(axis="x", labelsize=9, colors=COLOR_SLATE_DARK)
            ax.tick_params(axis="y", rotation=0, labelsize=9, colors=COLOR_SLATE_DARK)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_cm_text:
            st.write(
                f"Out of {len(artifacts['y_test']):,} test sessions, the model correctly classifies "
                f"{tn:,} non-purchasing sessions (True Negatives) and {tp:,} purchasing sessions "
                f"(True Positives), yielding {fp:,} False Positives and {fn:,} False Negatives. "
                f"While accuracy on the majority `False` class is very high ({tn / (tn + fp):.2%}), "
                f"recall on the minority `True` class is {recall_true:.2%} with {precision_true:.2%} "
                "precision, which is a common pattern under 84.5% / 15.5% class imbalance."
            )


def render_tab_prediction(df: pd.DataFrame, artifacts: dict) -> None:
    """Render Tab 6: Interactive Single-Row Prediction Form."""
    with st.container(border=True):
        st.subheader("Session Feature Input")
        st.write(
            "Adjust the 17 session variables below (pre-filled with dataset medians for numeric "
            "features and modes for categorical features) and click **Predict Purchase Intention** "
            "to run the trained Random Forest pipeline."
        )

    defaults_num = {
        col: (
            int(round(df[col].median()))
            if col in INTEGER_FEATURES
            else float(round(df[col].median(), 4))
        )
        for col in NUMERIC_FEATURES
    }
    mode_month = str(df["Month"].mode()[0])
    mode_visitor = str(df["VisitorType"].mode()[0])
    mode_weekend = bool(df["Weekend"].mode()[0])

    with st.form("prediction_form", border=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**1. Page & Browsing Activity**")
            administrative = st.number_input(
                "Administrative (pages)",
                min_value=0,
                max_value=50,
                value=defaults_num["Administrative"],
                step=1,
            )
            administrative_duration = st.number_input(
                "Administrative_Duration (sec)",
                min_value=0.0,
                max_value=5000.0,
                value=defaults_num["Administrative_Duration"],
                step=5.0,
            )
            informational = st.number_input(
                "Informational (pages)",
                min_value=0,
                max_value=50,
                value=defaults_num["Informational"],
                step=1,
            )
            informational_duration = st.number_input(
                "Informational_Duration (sec)",
                min_value=0.0,
                max_value=5000.0,
                value=defaults_num["Informational_Duration"],
                step=5.0,
            )
            product_related = st.number_input(
                "ProductRelated (pages)",
                min_value=0,
                max_value=1000,
                value=defaults_num["ProductRelated"],
                step=1,
            )
            product_related_duration = st.number_input(
                "ProductRelated_Duration (sec)",
                min_value=0.0,
                max_value=70000.0,
                value=defaults_num["ProductRelated_Duration"],
                step=20.0,
            )

        with c2:
            st.markdown("**2. Engagement & Bounce Metrics**")
            bounce_rates = st.number_input(
                "BounceRates",
                min_value=0.0,
                max_value=0.2,
                value=defaults_num["BounceRates"],
                step=0.005,
                format="%.4f",
            )
            exit_rates = st.number_input(
                "ExitRates",
                min_value=0.0,
                max_value=0.2,
                value=defaults_num["ExitRates"],
                step=0.005,
                format="%.4f",
            )
            page_values = st.number_input(
                "PageValues",
                min_value=0.0,
                max_value=500.0,
                value=defaults_num["PageValues"],
                step=1.0,
                format="%.2f",
            )
            special_day = st.selectbox(
                "SpecialDay (proximity 0.0 - 1.0)",
                options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                index=0,
            )
            month = st.selectbox(
                "Month",
                options=MONTH_ORDER,
                index=MONTH_ORDER.index(mode_month),
            )
            weekend = st.selectbox(
                "Weekend",
                options=[False, True],
                index=1 if mode_weekend else 0,
            )

        with c3:
            st.markdown("**3. Session & Visitor Context**")
            visitor_type = st.selectbox(
                "VisitorType",
                options=VISITOR_TYPES,
                index=VISITOR_TYPES.index(mode_visitor),
            )
            operating_systems = st.number_input(
                "OperatingSystems (code 1-8)",
                min_value=1,
                max_value=8,
                value=defaults_num["OperatingSystems"],
                step=1,
            )
            browser = st.number_input(
                "Browser (code 1-13)",
                min_value=1,
                max_value=13,
                value=defaults_num["Browser"],
                step=1,
            )
            region = st.number_input(
                "Region (code 1-9)",
                min_value=1,
                max_value=9,
                value=defaults_num["Region"],
                step=1,
            )
            traffic_type = st.number_input(
                "TrafficType (code 1-20)",
                min_value=1,
                max_value=20,
                value=defaults_num["TrafficType"],
                step=1,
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
            if pred_class:
                st.success("Predicted Outcome: Purchase Likely (Revenue = True)")
            else:
                st.info("Predicted Outcome: No Purchase (Revenue = False)")

            res_left, res_right = st.columns([1.15, 1.85])
            with res_left:
                st.markdown("**Class Probability Breakdown**")
                st.caption(f"Purchase Likely (Revenue = True): {prob_true:.2%}")
                st.progress(min(max(prob_true, 0.0), 1.0))
                st.caption(f"No Purchase (Revenue = False): {prob_false:.2%}")
                st.progress(min(max(prob_false, 0.0), 1.0))

            with res_right:
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("P(No Purchase)", f"{prob_false:.2%}")
                r2.metric("P(Purchase)", f"{prob_true:.2%}")
                r3.metric("Model Test Accuracy", f"{artifacts['test_accuracy']:.2%}")
                r4.metric("Model Test Error Rate", f"{artifacts['test_error_rate']:.2%}")


def main() -> None:
    st.set_page_config(
        page_title="Online Shoppers Purchasing Intention",
        layout="wide",
    )
    inject_editorial_styles()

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
