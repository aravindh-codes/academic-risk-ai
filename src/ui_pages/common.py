"""Shared presentation and prediction services for dashboard pages."""

import hashlib
import json
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import DMatrix, XGBClassifier

from src import database, explainability, shap_validation, train_model, what_if


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES = train_model.FEATURE_COLUMNS
CLASS_NAMES = train_model.CLASS_NAMES
CLASS_COLORS = {
    "Low Risk": "#427a64",
    "Moderate Risk": "#a67628",
    "High Risk": "#a64c4c",
}


def page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div style="margin-bottom: 1.25rem;">
            <div style="display: inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em; color: #3B82F6; background: rgba(59, 130, 246, 0.1); padding: 0.25rem 0.65rem; border-radius: 9999px; margin-bottom: 0.5rem;">
                {eyebrow.upper()}
            </div>
            <h1 style="font-size: 2.1rem; font-weight: 800; color: #0F172A; margin: 0 0 0.35rem 0; letter-spacing: -0.03em;">{title}</h1>
            <p style="font-size: 0.98rem; color: #64748B; margin: 0; max-width: 820px; line-height: 1.5;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()


@st.cache_resource(show_spinner="Loading the saved XGBoost model...")
def load_model() -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(train_model.MODEL_PATH)
    if model.n_features_in_ != len(FEATURES):
        raise ValueError("Saved model feature count does not match the feature list.")
    if list(model.classes_) != train_model.CLASS_LABELS:
        raise ValueError("Saved model class labels do not match the documented classes.")
    return model


@st.cache_data(ttl=120, show_spinner=False)
def load_synthetic_dataset() -> pd.DataFrame:
    return pd.read_csv(train_model.DATA_PATH)


@st.cache_data(ttl=600, show_spinner=False)
def load_evaluation_results() -> dict[str, Any]:
    path = PROJECT_ROOT / "evaluation" / "evaluation_results.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Connecting to the configured MySQL database...")
def initialize_database_and_seed() -> bool:
    database.initialize_database()
    dataset = load_synthetic_dataset()
    records = dataset.to_dict(orient="records")
    for index, record in enumerate(records):
        record["source_record_id"] = f"dataset_{index:04d}"

    existing_sources = database.get_student_source_ids()
    missing_records = [
        record for record in records
        if record["source_record_id"] not in existing_sources
    ]
    if missing_records:
        database.insert_student_records(missing_records, source_prefix="dataset")

    database.synchronize_student_identities(
        [
            {
                "source_record_id": record["source_record_id"],
                "student_code": record["student_code"],
                "full_name": record["full_name"],
                "gender": record["gender"],
            }
            for record in records
        ]
    )
    database.assign_missing_student_identities()
    invalidate_database_caches()
    return True


@st.cache_data(ttl=60, show_spinner=False)
def load_students() -> list[dict[str, Any]]:
    return database.get_students()


@st.cache_data(ttl=15, show_spinner=False)
def load_dashboard_summary() -> dict[str, Any]:
    return database.get_dashboard_summary(recent_limit=8)


@st.cache_data(ttl=15, show_spinner=False)
def load_recent_history(limit: int = 200) -> list[dict[str, Any]]:
    return database.get_recent_prediction_history(limit)


@st.cache_data(ttl=30, show_spinner=False)
def load_student_history(student_id: int) -> list[dict[str, Any]]:
    return database.get_student_prediction_history(student_id)


@st.cache_data(ttl=900, show_spinner="Calculating global TreeSHAP values...")
def load_global_importance() -> pd.DataFrame:
    model = load_model()
    dataset = load_synthetic_dataset()
    features = dataset[FEATURES]
    _, values, _ = explainability.calculate_shap_values(model, features)
    return explainability.calculate_global_importance(values, list(FEATURES))


def get_database_state() -> tuple[bool, str]:
    try:
        initialize_database_and_seed()
        return True, ""
    except (database.DatabaseConnectionError, database.DatabaseOperationError) as error:
        return False, str(error)


def invalidate_database_caches() -> None:
    load_dashboard_summary.clear()
    load_recent_history.clear()
    load_students.clear()
    load_student_history.clear()


def build_feature_frame(values: dict[str, float]) -> pd.DataFrame:
    return what_if.feature_frame_from_values(values)


@st.cache_data(ttl=1800, max_entries=512, show_spinner=False)
def run_what_if_prediction(values: tuple[float, ...]) -> dict[str, Any]:
    """Evaluate one temporary scenario without writing predictions or records."""
    if len(values) != len(FEATURES):
        raise ValueError("Scenario values do not match the trained feature count.")
    feature_values = dict(zip(FEATURES, values))
    feature_frame = what_if.feature_frame_from_values(feature_values)
    return what_if.evaluate_scenario(load_model(), feature_frame)


def _assessment_signature(
    student_id: int | None,
    feature_frame: pd.DataFrame,
) -> str:
    values = [
        [name, float(feature_frame.iloc[0][name])]
        for name in FEATURES
    ]
    signature = json.dumps(
        {"student_id": student_id, "features": values},
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(signature.encode("utf-8")).hexdigest()


def clear_conversation_for_new_context(context_id: str) -> None:
    if st.session_state.get("assistant_context_id") != context_id:
        st.session_state["assistant_context_id"] = context_id
        st.session_state["assistant_messages"] = []


def run_prediction(
    values: dict[str, float],
    selected_student_id: int | None,
    database_ready: bool,
    student_identity: dict[str, str] | None = None,
) -> dict[str, Any]:
    feature_frame = build_feature_frame(values)
    signature = _assessment_signature(selected_student_id, feature_frame)
    previous_predictions = st.session_state.setdefault("prediction_cache", {})
    if signature in previous_predictions:
        result = previous_predictions[signature]
        if student_identity is not None:
            result["student_identity"] = {
                "student_code": student_identity["student_code"],
                "full_name": student_identity["full_name"],
            }
        elif (
            database_ready
            and result.get("student_id") is not None
            and not result.get("student_identity")
        ):
            try:
                database.assign_missing_student_identities()
                stored_identity = database.get_student_identity(result["student_id"])
                result["student_identity"] = {
                    "student_code": stored_identity["student_code"],
                    "full_name": stored_identity["full_name"],
                }
            except (
                database.DatabaseConnectionError,
                database.DatabaseOperationError,
            ) as error:
                result["persistence_warning"] = str(error)
        st.session_state["active_assessment"] = result
        clear_conversation_for_new_context(result["context_id"])
        return result

    model = load_model()
    predicted_class = int(model.predict(feature_frame)[0])
    probabilities = model.predict_proba(feature_frame)[0]
    class_probabilities = {
        CLASS_NAMES[int(class_id)]: float(probability)
        for class_id, probability in zip(model.classes_, probabilities)
    }
    predicted_category = CLASS_NAMES[predicted_class]
    if max(class_probabilities, key=class_probabilities.get) != predicted_category:
        raise RuntimeError("Model class and maximum probability disagree.")

    _, shap_values, base_values = explainability.calculate_shap_values(
        model, feature_frame
    )
    shap_category, contribution_frame, student_explanation = explainability.explain_student(
        model,
        feature_frame,
        shap_values,
        base_values,
        student_index=0,
    )
    if shap_category != predicted_category:
        raise RuntimeError("SHAP and XGBoost disagree on the predicted class.")
    contributions = contribution_frame.to_dict(orient="records")
    shap_base_value = float(np.asarray(student_explanation.base_values).item())
    shap_output_estimate = shap_base_value + sum(
        float(item["shap_contribution"]) for item in contributions
    )
    model_output = model.get_booster().predict(
        DMatrix(feature_frame),
        output_margin=True,
    )
    model_class_output = float(model_output.reshape(1, -1)[0, predicted_class])
    if not np.isclose(shap_output_estimate, model_class_output, rtol=1e-4, atol=1e-3):
        raise RuntimeError(
            "The SHAP baseline and contributions do not sum to the predicted "
            "class's XGBoost raw output."
        )

    shap_validation.validate_shap_integrity(
        model=model,
        feature_frame=feature_frame,
        predicted_class=predicted_class,
        shap_contributions=contributions,
        shap_base_value=shap_base_value,
        class_probabilities=class_probabilities,
        predicted_category=predicted_category,
    )

    active_student_id = selected_student_id
    prediction_id = None
    persistence_warning = None
    active_identity = (
        {
            "student_code": student_identity["student_code"],
            "full_name": student_identity["full_name"],
        }
        if student_identity is not None
        else None
    )
    if database_ready:
        try:
            if active_student_id is None:
                source_id = "manual_" + signature[:32]
                student_record: dict[str, Any] = {
                    "source_record_id": source_id,
                    **values,
                    "student_group": "manual_entry",
                    "academic_risk": None,
                }
                active_student_id = database.insert_student_records(
                    [student_record],
                    source_prefix="manual",
                )[0]
                database.assign_missing_student_identities()
            stored_identity = database.get_student_identity(active_student_id)
            active_identity = {
                "student_code": stored_identity["student_code"],
                "full_name": stored_identity["full_name"],
            }
            prediction_id = database.save_prediction(
                active_student_id,
                predicted_category,
                class_probabilities,
            )
            database.save_shap_contributions(prediction_id, contributions)
            invalidate_database_caches()
        except (database.DatabaseConnectionError, database.DatabaseOperationError) as error:
            persistence_warning = str(error)

    context_id = f"{signature}:{active_student_id}"
    result: dict[str, Any] = {
        "context_id": context_id,
        "student_id": active_student_id,
        "student_identity": active_identity,
        "prediction_id": prediction_id,
        "predicted_category": predicted_category,
        "class_probabilities": class_probabilities,
        "feature_values": {name: float(values[name]) for name in FEATURES},
        "shap_contributions": contributions,
        "shap_base_value": shap_base_value,
        "shap_model_output": model_class_output,
        "probabilities_are_close": (
            sorted(class_probabilities.values(), reverse=True)[0]
            - sorted(class_probabilities.values(), reverse=True)[1]
            < 0.10
        ),
        "persistence_warning": persistence_warning,
    }
    if len(previous_predictions) >= 30:
        previous_predictions.pop(next(iter(previous_predictions)))
    previous_predictions[signature] = result
    st.session_state["active_assessment"] = result
    clear_conversation_for_new_context(context_id)
    return result


def risk_distribution_chart(
    distribution: dict[str, int],
    title: str,
) -> alt.Chart:
    frame = pd.DataFrame(
        [
            {"Category": name, "Assessments": int(distribution.get(name, 0))}
            for name in CLASS_NAMES
        ]
    )
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("Assessments:Q", title="Recorded assessments", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Category:N", title=None, sort=CLASS_NAMES),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=CLASS_NAMES,
                    range=[CLASS_COLORS[name] for name in CLASS_NAMES],
                ),
                legend=None,
            ),
            tooltip=["Category:N", "Assessments:Q"],
        )
        .properties(title=title, height=150)
    )


def display_assessment_result(result: dict[str, Any]) -> None:
    category = result["predicted_category"]
    identity = result.get("student_identity")
    
    badge_class = {
        "Low Risk": "low",
        "Moderate Risk": "mod",
        "High Risk": "high",
    }[category]

    badge_icon = {
        "Low Risk": "✓",
        "Moderate Risk": "⚠",
        "High Risk": "✕",
    }[category]

    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.9) 100%); border: 1px solid #E2E8F0; border-radius: 1rem; padding: 1.25rem 1.5rem; box-shadow: 0 4px 6px -1px rgba(15,23,42,0.06); margin-bottom: 1.25rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem;">
                <div>
                    <div style="font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; color: #64748B; text-transform: uppercase;">Assessment Outcome</div>
                    <div style="font-size: 1.25rem; font-weight: 800; color: #0F172A; margin-top: 2px;">
                        {identity['full_name'] + ' · ' + identity['student_code'] if identity else 'Direct Assessment'}
                    </div>
                </div>
                <div class="risk-badge {badge_class}" style="font-size: 1rem; padding: 0.45rem 1.1rem;">
                    <span>{badge_icon}</span>
                    <span>{category}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True):
        for name in CLASS_NAMES:
            prob = result['class_probabilities'][name]
            st.metric(name, f"{prob:.1%}", border=True)

    if result["probabilities_are_close"]:
        st.warning(
            "Close-margin notice: The top two class probabilities are within 10 percentage points. "
            "Consider reviewing borderline feature factors.",
            icon=":material/info:",
        )
    if result.get("persistence_warning"):
        st.caption(
            "Database note: Assessment calculated live (storage warning: "
            + result["persistence_warning"]
            + ")"
        )


def _risk_color(category: str) -> str:
    return {
        "Low Risk": "green",
        "Moderate Risk": "orange",
        "High Risk": "red",
    }[category]
