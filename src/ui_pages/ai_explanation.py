"""Grounded local Qwen conversational page."""

import streamlit as st

from src import ai_agent, database, shap_validation
from src.ui_pages.common import (
    clear_conversation_for_new_context,
    invalidate_database_caches,
    page_header,
)


page_header(
    "Local Qwen 3:4B · Evidence-grounded",
    "AI explanation",
    "Ask about project methods, SHAP, responsible use, or the current assessment. "
    "Qwen explains fixed model evidence; it does not produce or change predictions.",
)

simulation = st.session_state.get("active_what_if_simulation")
scenario_comparison = None
if simulation:
    original = simulation["original"]
    hypothetical = simulation["hypothetical"]
    scenario_comparison = {
        label: {
            "predicted_category": result["predicted_category"],
            "class_probabilities": result["class_probabilities"],
            "feature_values": result["feature_values"],
            "shap_contributions": result["shap_contributions"],
        }
        for label, result in (
            ("original", original),
            ("hypothetical", hypothetical),
        )
    }
    assessment = {
        **original,
        "context_id": f"what-if:{simulation['scenario_id']}",
        "student_identity": simulation["student_identity"],
        "prediction_id": None,
    }
else:
    assessment = st.session_state.get("active_assessment")
context_id = (
    f"what-if:{simulation['scenario_id']}"
    if simulation
    else assessment["context_id"] if assessment else "project-general"
)
clear_conversation_for_new_context(context_id)

if simulation and assessment:
    identity = simulation["student_identity"]
    st.info(
        f"Hypothetical comparison for **{identity['full_name']}** "
        f"({identity['student_code']}). The scenario is temporary and does not "
        "change the student's stored record."
    )
    original_column, hypothetical_column = st.columns(2, gap="large")
    for column, label, result in (
        (original_column, "Original prediction", simulation["original"]),
        (hypothetical_column, "Hypothetical prediction", simulation["hypothetical"]),
    ):
        with column:
            st.markdown(f"**{label}: {result['predicted_category']}**")
            with st.container(horizontal=True):
                for category, probability in result["class_probabilities"].items():
                    st.metric(category, f"{probability:.1%}", border=True)
    with st.expander("Evidence supplied to the explanation agent"):
        evidence_rows = []
        for label, result in (
            ("Original", simulation["original"]),
            ("Hypothetical", simulation["hypothetical"]),
        ):
            for item in result["shap_contributions"]:
                evidence_rows.append(
                    {
                        "Scenario": label,
                        "Predicted class": result["predicted_category"],
                        "Feature": item["feature_name"].replace("_", " "),
                        "Value": item["feature_value"],
                        "SHAP contribution": item["shap_contribution"],
                        "Direction": item["contribution_direction"],
                    }
                )
        st.dataframe(
            evidence_rows,
            width="stretch",
            hide_index=True,
            alt="Original and hypothetical model outputs and predicted-class SHAP evidence.",
        )
        st.caption(
            "Each scenario uses SHAP contributions for its own predicted class. "
            "They are raw model-output attributions, not probability changes or "
            "causal effects."
        )
    if simulation["hypothetical"]["probabilities_are_close"]:
        st.warning(
            "The hypothetical prediction is flagged as less certain because its "
            "top two class probabilities are close."
        )
elif assessment:
    identity = assessment.get("student_identity")
    student_reference = (
        f" for **{identity['full_name']}** ({identity['student_code']})"
        if identity
        else ""
    )
    st.info(
        f"Current assessment{student_reference}: **{assessment['predicted_category']}**. "
        "Only this assessment's supplied probabilities and SHAP values will be "
        "available to the explanation agent."
    )
    with st.container(horizontal=True):
        for category, probability in assessment["class_probabilities"].items():
            st.metric(category, f"{probability:.1%}", border=True)
    with st.expander("Evidence supplied to the explanation agent"):
        evidence = sorted(
            assessment["shap_contributions"],
            key=lambda row: abs(row["shap_contribution"]),
            reverse=True,
        )
        st.dataframe(
            [
                {
                    "Feature": row["feature_name"].replace("_", " "),
                    "Value": row["feature_value"],
                    "SHAP contribution": row["shap_contribution"],
                    "Direction": row["contribution_direction"],
                }
                for row in evidence
            ],
            width="stretch",
            hide_index=True,
            alt="Actual feature values and predicted-class SHAP contributions supplied to Qwen.",
        )
        st.caption(
            "SHAP contributions are in raw model-output units relative to a "
            "baseline; they do not prove causation."
        )
else:
    st.caption(
        "No active assessment is selected. General project questions are available; "
        "student-specific values are not."
    )

try:
    model_available = ai_agent.check_model_available()
except ai_agent.OllamaConnectionError as error:
    model_available = False
    st.error(str(error), icon=":material/wifi_off:")
if model_available:
    st.success("Local Ollama service is reachable and qwen3:4b is installed.")
else:
    st.warning(
        "qwen3:4b is not available in the local Ollama service. Start Ollama and "
        "install the configured model to enable responses."
    )

messages = st.session_state.setdefault("assistant_messages", [])
if st.button("Clear conversation", key="clear_assistant_conversation"):
    st.session_state["assistant_messages"] = []
    messages = st.session_state["assistant_messages"]
    st.rerun()

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

typed_question = st.chat_input(
    "Ask a question about the system or current assessment",
    disabled=not model_available,
    submit_mode="disable",
    key="assistant_chat_input",
)
question = typed_question
if question:
    messages = st.session_state.setdefault("assistant_messages", [])
    previous_history = list(messages)
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Waiting for the local explanation response..."):
            try:
                if assessment:
                    answer = ai_agent.explain_prediction(
                        assessment["predicted_category"],
                        assessment["class_probabilities"],
                        assessment["shap_contributions"],
                        question,
                        conversation_history=previous_history,
                        student_identity=assessment.get("student_identity"),
                        scenario_comparison=scenario_comparison,
                    )
                else:
                    answer = ai_agent.explain_prediction(
                        question=question,
                        conversation_history=previous_history,
                    )
                st.markdown(answer)
                if assessment:
                    try:
                        fidelity = shap_validation.validate_agent_shap_fidelity(
                            agent_response=answer,
                            predicted_category=assessment["predicted_category"],
                            class_probabilities=assessment["class_probabilities"],
                            shap_contributions=assessment["shap_contributions"],
                        )
                        if fidelity.get("warnings"):
                            for warning in fidelity["warnings"]:
                                st.caption(f":material/warning: {warning}")
                    except shap_validation.AgentShapFidelityError as fidelity_error:
                        st.warning(
                            "The explanation agent's response may contain "
                            "inaccurate SHAP details. Verify values against "
                            f"the evidence table above. ({fidelity_error})"
                        )
                messages.append({"role": "assistant", "content": answer})
                if (
                    not scenario_comparison
                    and assessment
                    and assessment.get("prediction_id") is not None
                ):
                    database.save_explanation(
                        assessment["prediction_id"],
                        assessment["shap_contributions"],
                        answer,
                    )
                    invalidate_database_caches()
            except ai_agent.OllamaConnectionError as error:
                answer = (
                    "The local Ollama request failed. Check that the service is "
                    f"running and `{ai_agent.MODEL_NAME}` is available. {error}"
                )
                st.error(answer)
                messages.append({"role": "assistant", "content": answer})
            except (
                database.DatabaseConnectionError,
                database.DatabaseOperationError,
            ) as error:
                st.warning(
                    "The response was generated, but could not be saved to MySQL: "
                    f"{error}"
                )
            except (ValueError, RuntimeError) as error:
                answer = f"The explanation could not be completed: {error}"
                st.error(answer)
                messages.append({"role": "assistant", "content": answer})
