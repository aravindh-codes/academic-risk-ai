"""System description and methodology page."""

import streamlit as st

from src.ui_pages.common import FEATURES, load_evaluation_results, page_header


page_header(
    "System notes",
    "About the system",
    "A compact overview of the prototype's intended scope, data, and technical flow.",
)

st.subheader("Purpose")
st.write(
    "Academic Risk AI demonstrates a local, explainable multiclass classification "
    "workflow for synthetic academic records. It explores how a fixed XGBoost "
    "prediction can be inspected with SHAP and described with a locally hosted "
    "language model."
)

st.subheader("Technical flow")
with st.container(border=True):
    st.markdown(
        "Synthetic CSV → saved XGBoost model → class probabilities → "
        "class-specific TreeSHAP evidence → optional Qwen explanation → "
        "MySQL history."
    )
    st.caption(
        "The language model is not connected to the predictor. Model training is "
        "a separate script and does not run during app startup."
    )

st.subheader("Dataset and feature order")
st.write(
    "The supplied dataset contains 1,500 generated records. It contains no real "
    "student data and uses no external dataset. The synthetic `group` column is "
    "retained only for descriptive analysis and is not a training input."
)
st.code(", ".join(FEATURES))

evaluation = load_evaluation_results()
if evaluation:
    st.subheader("Evaluation snapshot")
    metrics = evaluation["metrics"]
    st.write(
        f"On the original stratified synthetic holdout of {evaluation['test_rows']} "
        f"records, weighted F1 was {metrics['f1_weighted']:.1%} and accuracy was "
        f"{metrics['accuracy']:.1%}. This is not a real-world performance estimate."
    )

st.subheader("Project documentation")
st.write(
    "Additional methodology and deployment details are maintained in "
    "`docs/MODEL_CARD.md`, `docs/SYSTEM_CARD.md`, `docs/DEPLOYMENT.md`, and "
    "`docs/project_knowledge.json`."
)
st.warning(
    "Experimental prototype only. Predictions must not be used to make "
    "consequential decisions about real students."
)
