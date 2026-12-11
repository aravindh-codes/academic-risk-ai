"""Temporary academic-risk scenarios using the existing model and SHAP pipeline."""

import copy

import altair as alt
import pandas as pd
import streamlit as st

from src import database, what_if
from src.ui_pages.common import (
    CLASS_COLORS,
    CLASS_NAMES,
    FEATURES,
    clear_conversation_for_new_context,
    load_students,
    page_header,
    run_what_if_prediction,
)


page_header(
    "Interactive Simulation Studio",
    "What-If Academic Trajectory Simulator",
    "Simulate hypothetical interventions by dynamically adjusting student academic metrics. Changes are temporary and do not alter official records.",
)


def _reset_scenario(student_id: int) -> None:
    st.session_state["what_if_reset_pending"] = student_id
    st.session_state["active_what_if_simulation"] = None
    clear_conversation_for_new_context(f"what-if-reset:{student_id}")


try:
    students = load_students()
except (database.DatabaseConnectionError, database.DatabaseOperationError) as error:
    st.error(f"Student records could not be loaded from database: {error}")
    st.stop()

if not students:
    st.info("No stored student records available for simulation.")
    st.stop()

student_options = {int(row["student_id"]): row for row in students}

sel_col, _ = st.columns([2, 1])
with sel_col:
    selected_student_id = st.selectbox(
        "Select cohort student for scenario simulation",
        options=list(student_options),
        format_func=lambda value: (
            f"{student_options[value].get('full_name', 'Unnamed')}  ·  "
            f"{student_options[value].get('student_code', 'ID unavailable')}"
        ),
        help="Search by student name or student code.",
        key="what_if_student",
    )

student = student_options[selected_student_id]
active_simulation = st.session_state.get("active_what_if_simulation")
if active_simulation and active_simulation["student_id"] != selected_student_id:
    st.session_state["active_what_if_simulation"] = None
    clear_conversation_for_new_context(f"what-if-selection:{selected_student_id}")
    active_simulation = None

identity = {
    "student_code": student["student_code"],
    "full_name": student["full_name"],
}

missing_features = [
    feature
    for feature in FEATURES
    if student.get(feature) is None or pd.isna(student[feature])
]
if missing_features:
    st.warning(
        f"This student record is missing: {', '.join(missing_features)}. Scenario simulation requires complete baseline values."
    )
    st.stop()

original_values = {
    feature: float(student[feature])
    for feature in FEATURES
}

if st.session_state.pop("what_if_reset_pending", None) == selected_student_id:
    for feature, value in original_values.items():
        key = what_if.scenario_widget_key(selected_student_id, feature)
        st.session_state[key] = int(value) if feature == "missed_deadlines" else value

try:
    original = run_what_if_prediction(
        tuple(original_values[feature] for feature in FEATURES)
    )
except (ValueError, RuntimeError) as error:
    st.error(f"Current baseline could not be calculated: {error}")
    st.stop()

orig_cat = original['predicted_category']
badge_class = "low" if orig_cat == "Low Risk" else "mod" if orig_cat == "Moderate Risk" else "high"

# Baseline Header Card
st.markdown(
    f"""
    <div style="background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.95) 100%); border: 1px solid #E2E8F0; border-radius: 0.85rem; padding: 1.1rem 1.4rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04); margin-bottom: 1.25rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.8rem;">
            <div>
                <div style="font-size: 0.72rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.08em;">Baseline Student Profile</div>
                <div style="font-size: 1.25rem; font-weight: 800; color: #0F172A;">{identity['full_name']} · <span style="font-family: monospace; color: #3B82F6;">{identity['student_code']}</span></div>
            </div>
            <div style="display: flex; align-items: center; gap: 0.6rem;">
                <span style="font-size: 0.85rem; color: #64748B; font-weight: 600;">Baseline Classification:</span>
                <span class="risk-badge {badge_class}">{orig_cat}</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Baseline Probability Bar
with st.container(horizontal=True):
    for cat in CLASS_NAMES:
        prob = original['class_probabilities'][cat]
        st.metric(f"Baseline {cat}", f"{prob:.1%}", border=True)

st.write("")
st.markdown("### Interactive Intervention Sliders")
st.caption("Drag sliders to simulate outcomes of academic support interventions (e.g. tutoring, study hours increase).")

with st.form("what_if_scenario_form"):
    left, right = st.columns(2, gap="large")
    changes: dict[str, float] = {}
    for index, feature in enumerate(FEATURES):
        column = left if index % 2 == 0 else right
        low, high = what_if.FEATURE_BOUNDS[feature]
        step = {
            "attendance": 0.5,
            "internal_marks": 0.5,
            "assignment_completion": 0.5,
            "study_hours": 0.5,
            "previous_gpa": 0.05,
            "class_participation": 0.5,
            "missed_deadlines": 1.0,
        }[feature]
        with column:
            orig_val = original_values[feature]
            changes[feature] = st.slider(
                f"{feature.replace('_', ' ').capitalize()} (Baseline: {orig_val:g})",
                min_value=int(low) if feature == "missed_deadlines" else low,
                max_value=int(high) if feature == "missed_deadlines" else high,
                value=(
                    int(original_values[feature])
                    if feature == "missed_deadlines"
                    else original_values[feature]
                ),
                step=int(step) if feature == "missed_deadlines" else step,
                key=what_if.scenario_widget_key(selected_student_id, feature),
            )

    btn_run, btn_reset = st.columns([1.5, 1])
    with btn_run:
        simulate = st.form_submit_button(
            "Simulate Intervention Scenario",
            type="primary",
            width="stretch",
        )
    with btn_reset:
        st.form_submit_button(
            "Reset to Baseline",
            width="stretch",
            on_click=_reset_scenario,
            args=(selected_student_id,),
        )

if simulate:
    try:
        hypothetical_values = what_if.create_hypothetical_values(
            original_values,
            changes,
        )
        hypothetical = run_what_if_prediction(
            tuple(hypothetical_values[feature] for feature in FEATURES)
        )
        scenario_signature = tuple(
            hypothetical_values[feature] for feature in FEATURES
        )
        scenario_id = f"{selected_student_id}:{scenario_signature!r}"
        simulation = {
            "scenario_id": scenario_id,
            "student_id": selected_student_id,
            "student_identity": identity,
            "original": copy.deepcopy(original),
            "hypothetical": copy.deepcopy(hypothetical),
        }
        st.session_state["active_what_if_simulation"] = simulation
        clear_conversation_for_new_context(f"what-if:{scenario_id}")
        active_simulation = simulation
    except (ValueError, RuntimeError) as error:
        st.error(f"Simulation error: {error}")
        active_simulation = None

if active_simulation and active_simulation["student_id"] == selected_student_id:
    original_result = active_simulation["original"]
    hypothetical_result = active_simulation["hypothetical"]
    
    st.divider()
    st.markdown("### Simulation Impact Analysis")

    orig_c = original_result["predicted_category"]
    hypo_c = hypothetical_result["predicted_category"]
    original_idx = CLASS_NAMES.index(orig_c)
    hypo_idx = CLASS_NAMES.index(hypo_c)

    res_badge = "low" if hypo_c == "Low Risk" else "mod" if hypo_c == "Moderate Risk" else "high"
    
    if hypo_idx < original_idx:
        change_text = f"Favorable trajectory: Risk category reduced from {orig_c} → {hypo_c}!"
        delta_color = "#10B981"
        banner_bg = "linear-gradient(135deg, rgba(16,185,129,0.15) 0%, rgba(16,185,129,0.03) 100%)"
        banner_border = "rgba(16,185,129,0.3)"
    elif hypo_idx > original_idx:
        change_text = f"Adverse shift: Risk escalated from {orig_c} → {hypo_c}."
        delta_color = "#EF4444"
        banner_bg = "linear-gradient(135deg, rgba(239,68,68,0.15) 0%, rgba(239,68,68,0.03) 100%)"
        banner_border = "rgba(239,68,68,0.3)"
    else:
        change_text = f"Maintained stability: Prediction remains {hypo_c}."
        delta_color = "#3B82F6"
        banner_bg = "linear-gradient(135deg, rgba(59,130,246,0.12) 0%, rgba(59,130,246,0.03) 100%)"
        banner_border = "rgba(59,130,246,0.25)"

    st.markdown(
        f"""
        <div style="background: {banner_bg}; border: 1px solid {banner_border}; border-radius: 0.85rem; padding: 1.1rem 1.4rem; margin-bottom: 1.25rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.6rem;">
                <div style="font-size: 1.08rem; font-weight: 700; color: #0F172A;">
                    {change_text}
                </div>
                <div>
                    <span class="risk-badge {res_badge}">Simulated: {hypo_c}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Side-by-side probability delta cards
    col_cards = st.columns(3)
    for idx, cat in enumerate(CLASS_NAMES):
        p_orig = original_result["class_probabilities"][cat]
        p_hypo = hypothetical_result["class_probabilities"][cat]
        p_diff = (p_hypo - p_orig) * 100
        with col_cards[idx]:
            st.metric(
                label=f"{cat}",
                value=f"{p_hypo:.1%}",
                delta=f"{p_diff:+.1f}% vs baseline",
                border=True,
            )

    st.write("")

    # Interactive Probability Comparison Chart
    col_chart1, col_chart2 = st.columns(2, gap="large")

    with col_chart1:
        st.subheader("Probability Shift")
        prob_rows = []
        for cat in CLASS_NAMES:
            prob_rows.append({"Category": cat, "Scenario": "Baseline", "Probability": original_result["class_probabilities"][cat]})
            prob_rows.append({"Category": cat, "Scenario": "Intervention", "Probability": hypothetical_result["class_probabilities"][cat]})
        
        prob_chart_df = pd.DataFrame(prob_rows)
        p_chart = (
            alt.Chart(prob_chart_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Category:N", title=None, sort=list(CLASS_NAMES)),
                xOffset="Scenario:N",
                y=alt.Y("Probability:Q", title="Probability", axis=alt.Axis(format="%")),
                color=alt.Color(
                    "Scenario:N",
                    scale=alt.Scale(domain=["Baseline", "Intervention"], range=["#94A3B8", "#263B5B"]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[
                    alt.Tooltip("Category:N"),
                    alt.Tooltip("Scenario:N"),
                    alt.Tooltip("Probability:Q", format=".1%"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(p_chart, width="stretch")

    with col_chart2:
        st.subheader("Feature Shifts")
        delta_rows = []
        for feat in FEATURES:
            ov = original_result["feature_values"][feat]
            hv = hypothetical_result["feature_values"][feat]
            delta_rows.append({
                "Feature": feat.replace("_", " ").capitalize(),
                "Baseline": ov,
                "Simulated": hv,
                "Delta": hv - ov,
            })
        delta_df = pd.DataFrame(delta_rows)
        st.dataframe(
            delta_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Baseline": st.column_config.NumberColumn(format="%.2f"),
                "Simulated": st.column_config.NumberColumn(format="%.2f"),
                "Delta": st.column_config.NumberColumn(format="%+.2f"),
            },
        )

