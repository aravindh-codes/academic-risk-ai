"""Model evaluation and global feature insight page."""

import altair as alt
import pandas as pd
import streamlit as st

from src.ui_pages.common import (
    CLASS_COLORS,
    CLASS_NAMES,
    get_database_state,
    load_evaluation_results,
    load_global_importance,
    page_header,
)


page_header(
    "Model Evaluation & Telemetry",
    "Predictive Performance & Insights",
    "Inspect the trained multi-class XGBoost classifier's evaluation metrics, holdout confusion matrix, and global TreeSHAP rankings.",
)

evaluation = load_evaluation_results()
if not evaluation:
    st.info("No saved model evaluation metrics found in directory.")
    st.stop()

metrics = evaluation["metrics"]
st.subheader("Performance Metrics (Stratified Holdout)")

# Immersive Performance Cards
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric(
        "Accuracy",
        f"{metrics['accuracy']:.1%}",
        delta="Benchmark: >90%",
        border=True,
    )
with m2:
    st.metric(
        "Weighted Precision",
        f"{metrics['precision_weighted']:.1%}",
        border=True,
    )
with m3:
    st.metric(
        "Weighted Recall",
        f"{metrics['recall_weighted']:.1%}",
        border=True,
    )
with m4:
    st.metric(
        "Weighted F1 Score",
        f"{metrics['f1_weighted']:.1%}",
        border=True,
    )

st.caption(
    f"Evaluated on {evaluation.get('test_rows', 300)} holdout records (stratified 80/20 test split, seed {evaluation.get('random_state', 42)})."
)

st.write("")

# Confusion Matrix and Per-Class Breakdown
col_mat, col_cls = st.columns([1.1, 1], gap="large")

with col_mat:
    st.subheader("Confusion Matrix")
    confusion = evaluation["confusion_matrix"]
    confusion_frame = pd.DataFrame(
        [
            {
                "Actual": CLASS_NAMES[actual],
                "Predicted": CLASS_NAMES[predicted],
                "Records": confusion[actual][predicted],
            }
            for actual in range(len(CLASS_NAMES))
            for predicted in range(len(CLASS_NAMES))
        ]
    )
    matrix_chart = (
        alt.Chart(confusion_frame)
        .mark_rect(stroke="#FFFFFF", strokeWidth=2, cornerRadius=3)
        .encode(
            x=alt.X("Predicted:N", title="Predicted Class", sort=CLASS_NAMES),
            y=alt.Y("Actual:N", title="Actual Class", sort=CLASS_NAMES),
            color=alt.Color(
                "Records:Q",
                scale=alt.Scale(scheme="blues"),
                legend=alt.Legend(title="Count", orient="bottom"),
            ),
            tooltip=["Actual:N", "Predicted:N", "Records:Q"],
        )
        .properties(height=230)
    )
    st.altair_chart(matrix_chart, width="stretch")

with col_cls:
    st.subheader("Class-Level Details")
    report = evaluation.get("classification_report", {})
    if report:
        class_report = pd.DataFrame(
            [
                {
                    "Risk Level": category,
                    "Precision": report[category]["precision"],
                    "Recall": report[category]["recall"],
                    "F1 Score": report[category]["f1-score"],
                    "Support": int(report[category]["support"]),
                }
                for category in CLASS_NAMES
            ]
        )
        st.dataframe(
            class_report,
            width="stretch",
            hide_index=True,
            column_config={
                "Precision": st.column_config.NumberColumn(format="%.1%"),
                "Recall": st.column_config.NumberColumn(format="%.1%"),
                "F1 Score": st.column_config.NumberColumn(format="%.1%"),
            },
        )
    else:
        st.caption("Detailed class report unavailable.")

st.divider()

# Global TreeSHAP Feature Ranking
st.subheader("Global Feature Importance (TreeSHAP)")
st.caption("Mean absolute SHAP contribution across cohort records and all three risk levels.")

try:
    importance = load_global_importance()
    importance["Feature"] = importance["feature_name"].str.replace(
        "_", " ", regex=False
    ).str.capitalize()
    
    importance_chart = (
        alt.Chart(importance)
        .mark_bar(cornerRadiusEnd=5, height=22)
        .encode(
            x=alt.X("mean_absolute_shap:Q", title="Mean Absolute TreeSHAP Weight"),
            y=alt.Y(
                "Feature:N",
                title=None,
                sort=importance.sort_values(
                    "mean_absolute_shap", ascending=False
                )["Feature"].tolist(),
            ),
            color=alt.Color(
                "mean_absolute_shap:Q",
                scale=alt.Scale(scheme="blues"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Feature:N"),
                alt.Tooltip("mean_absolute_shap:Q", title="Importance", format=".4f"),
            ],
        )
        .properties(height=240)
    )
    st.altair_chart(importance_chart, width="stretch")
except Exception as err:
    st.info(f"Global importance overview: {err}")

with st.expander("Model Configuration Specifications"):
    st.markdown(
        """
        - **Algorithm**: `XGBClassifier` (Gradient Boosted Trees)
        - **Objective**: `multi:softprob` (3-Class Probability Estimation)
        - **Hyperparameters**: 200 trees · max depth 4 · learning rate 0.10 · histogram tree method
        - **Features (7 strictly academic)**: attendance, internal marks, assignment completion, study hours, previous GPA, class participation, missed deadlines.
        """
    )

