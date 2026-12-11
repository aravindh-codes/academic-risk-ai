"""Responsible AI and limitations page."""

import pandas as pd
import streamlit as st

from src.ui_pages.common import load_evaluation_results, page_header


page_header(
    "Safety, scope, limitations",
    "Responsible AI",
    "The system is an experimental academic decision-support research prototype. "
    "It is not designed or validated for automatic academic or disciplinary decisions.",
)

st.error(
    "Do not use this prototype to make or automate real-student decisions, "
    "including grading, discipline, admissions, eligibility, or access to support."
)

st.subheader("Separation of responsibilities")
with st.container(border=True):
    st.markdown(
        "- **XGBoost** produces the sole class prediction and probabilities.\n"
        "- **SHAP** calculates evidence for the fitted model's predicted class.\n"
        "- **Qwen 3:4B** explains supplied evidence and project documentation only; "
        "it cannot access the model or alter a prediction.\n"
        "- **A human reviewer** remains responsible for any interpretation; the "
        "prototype should not substitute for professional judgment."
    )

st.subheader("Explanation faithfulness and hallucination")
st.write(
    "The AI assistant receives the current class probabilities and actual signed "
    "SHAP contributions from the Python prediction pipeline, plus a small set of "
    "retrieved project-knowledge sections. It does not receive model access. "
    "Structured output, evidence validation, and response guidance reduce—but do "
    "not eliminate—unsupported statements. The numeric model output and SHAP table "
    "are authoritative; generated prose can still be wrong."
)
st.write(
    "A positive SHAP value pushes the predicted class's model output upward from "
    "its baseline; a negative value pushes it downward. Contributions are not "
    "probability-point changes and do not establish causation."
)

st.subheader("Uncertainty")
st.write(
    "Class probabilities are model outputs, not guarantees. A top-two probability "
    "gap below 0.10 is flagged as less certain. This is a simple display rule, not "
    "a calibrated confidence estimate; no calibration study has been conducted."
)

st.subheader("Synthetic data and fairness")
st.write(
    "The dataset and group labels are synthetic. The group column is excluded from "
    "model training, and subgroup diagnostics are descriptive comparisons on a "
    "single synthetic holdout. Similarity or small gaps in this data cannot prove "
    "real-world fairness."
)

evaluation = load_evaluation_results()
if evaluation:
    diagnostics = evaluation["synthetic_group_diagnostics"]
    groups = diagnostics["groups"]
    group_frame = pd.DataFrame(
        [
            {
                "Synthetic group": name,
                "Holdout records": values["n"],
                "Accuracy": values["accuracy"],
                "Predicted high-risk rate": values["predicted_high_risk_rate"],
                "High-risk recall": values["high_risk_recall"],
            }
            for name, values in groups.items()
        ]
    )
    st.dataframe(
        group_frame,
        width="stretch",
        hide_index=True,
        alt="Exploratory synthetic subgroup metrics; not a fairness certification.",
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="percent"),
            "Predicted high-risk rate": st.column_config.NumberColumn(format="percent"),
            "High-risk recall": st.column_config.NumberColumn(format="percent"),
        },
    )
    st.write("Absolute gaps in this synthetic holdout:")
    gap_frame = pd.DataFrame(
        [
            {"Measure": label.replace("_", " "), "Absolute gap": value}
            for label, value in diagnostics["absolute_gaps"].items()
        ]
    )
    st.dataframe(
        gap_frame,
        width="stretch",
        hide_index=True,
        alt="Absolute synthetic subgroup metric gaps. These do not certify fairness.",
        column_config={
            "Absolute gap": st.column_config.NumberColumn(format="percent")
        },
    )
    st.caption(diagnostics["method"])
else:
    st.info("Subgroup evaluation results are unavailable.")

st.subheader("Testing not conducted")
for item in (
    "No real-world student data validation or prospective study.",
    "No formal fairness certification or evaluation on real populations.",
    "No probability calibration, repeated cross-validation, or confidence intervals.",
    "No causal evaluation, privacy impact assessment, or user study.",
):
    st.markdown(f"- {item}")

st.subheader("Appropriate use")
st.write(
    "Suitable scope: coursework, synthetic-data demonstrations, and research on "
    "explainable prediction workflows. Do not enter personally identifying "
    "information. Any future real-world study requires governance and privacy "
    "review, representative independent validation, stakeholder input, and "
    "meaningful human oversight."
)
