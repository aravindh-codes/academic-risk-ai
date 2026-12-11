"""Student selection and manual academic-risk assessment page."""

import altair as alt
import pandas as pd
import streamlit as st

from src.ui_pages.common import (
    FEATURES,
    build_feature_frame,
    clear_conversation_for_new_context,
    display_assessment_result,
    get_database_state,
    load_students,
    page_header,
    run_prediction,
)


page_header(
    "Assessment Engine",
    "Student Risk Assessment",
    "Evaluate student profiles using our trained XGBoost classifier and inspect local TreeSHAP attribution in real-time.",
)

database_ready, database_error = get_database_state()
students = []
if database_ready:
    try:
        students = load_students()
    except Exception as error:
        database_ready = False
        database_error = str(error)

if not database_ready:
    st.info(
        "Live MySQL mode is unavailable. You can use manual assessment and explore immediate predictions.",
        icon=":material/info:",
    )

input_mode = st.segmented_control(
    "Assessment Mode",
    options=["Stored student record", "Interactive custom assessment"],
    default="Stored student record" if students else "Interactive custom assessment",
    key="assessment_input_mode",
)

selected_student_id = None
feature_values: dict[str, float] = {}
predict_clicked = False
selected_student = {}

if input_mode == "Stored student record":
    if not students:
        st.info("No stored student records in database. Switch to 'Interactive custom assessment'.")
    else:
        student_options = {int(row["student_id"]): row for row in students}
        
        search_col, _ = st.columns([2, 1])
        with search_col:
            selected_student_id = st.selectbox(
                "Select student cohort member",
                options=list(student_options),
                format_func=lambda value: (
                    f"{student_options[value].get('full_name', 'Unnamed')}  ·  "
                    f"{student_options[value].get('student_code', 'ID unavailable')}"
                ),
                help="Choose from the verified cohort directory.",
                key="selected_student_record",
            )
        
        selected_student = student_options[selected_student_id]
        missing_features = [
            feature for feature in FEATURES if pd.isna(selected_student.get(feature))
        ]
        
        # Student Info Header Card
        s_name = selected_student.get('full_name', 'Student')
        s_code = selected_student.get('student_code', 'N/A')
        s_risk = selected_student.get('academic_risk')
        risk_label = (
            "Low Risk" if s_risk == 0 else "Moderate Risk" if s_risk == 1 else "High Risk" if s_risk == 2 else "Unassigned"
        )
        badge_cls = "low" if s_risk == 0 else "mod" if s_risk == 1 else "high"

        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.95) 100%); border: 1px solid #E2E8F0; border-radius: 0.85rem; padding: 1.1rem 1.4rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04); margin-bottom: 1.25rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.8rem;">
                    <div>
                        <div style="font-size: 0.72rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.08em;">Student Profile</div>
                        <div style="font-size: 1.25rem; font-weight: 800; color: #0F172A;">{s_name} · <span style="font-family: monospace; color: #3B82F6;">{s_code}</span></div>
                    </div>
                    <div>
                        <span class="risk-badge {badge_cls}">Benchmark: {risk_label}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not missing_features:
            feature_values = {
                feature: float(selected_student[feature]) for feature in FEATURES
            }

        # Compact Interactive Metrics View of the Student's data
        st.markdown("##### Academic Metrics Snapshot")
        m_cols = st.columns(4)
        m_items = [
            ("Attendance", f"{feature_values.get('attendance', 0):.1f}%"),
            ("Internal Marks", f"{feature_values.get('internal_marks', 0):.1f}%"),
            ("Assignments", f"{feature_values.get('assignment_completion', 0):.1f}%"),
            ("Study Hours / Day", f"{feature_values.get('study_hours', 0):.1f}h"),
            ("Previous GPA", f"{feature_values.get('previous_gpa', 0):.2f}"),
            ("Participation", f"{feature_values.get('class_participation', 0):.1f}/10"),
            ("Missed Deadlines", f"{int(feature_values.get('missed_deadlines', 0))}"),
            ("Record Status", "Verified"),
        ]
        for idx, (label, val) in enumerate(m_items):
            with m_cols[idx % 4]:
                st.metric(label, val, border=True)

        st.write("")
        btn_col, _ = st.columns([1.5, 3])
        with btn_col:
            predict_clicked = st.button(
                "Run Assessment",
                type="primary",
                key="stored_predict",
                disabled=bool(missing_features),
                width="stretch",
            )

else:
    st.markdown("##### Interactive Metric Sliders")
    st.caption("Adjust student metrics smoothly to see instant evaluation.")

    col1, col2 = st.columns(2, gap="large")
    with col1:
        att = st.slider("Attendance (%)", 0.0, 100.0, 78.0, 0.5, key="interactive_att")
        marks = st.slider("Internal Marks (%)", 0.0, 100.0, 72.0, 0.5, key="interactive_marks")
        assign = st.slider("Assignment Completion (%)", 0.0, 100.0, 80.0, 0.5, key="interactive_assign")
        study = st.slider("Study Hours / Day", 0.0, 12.0, 4.0, 0.25, key="interactive_study")
    with col2:
        gpa = st.slider("Previous GPA (0.0 – 4.0)", 0.0, 4.0, 2.85, 0.05, key="interactive_gpa")
        part = st.slider("Class Participation (0 – 10)", 0.0, 10.0, 6.0, 0.5, key="interactive_part")
        deadlines = st.slider("Missed Deadlines Count", 0, 10, 1, 1, key="interactive_deadlines")

    feature_values = {
        "attendance": att,
        "internal_marks": marks,
        "assignment_completion": assign,
        "study_hours": study,
        "previous_gpa": gpa,
        "class_participation": part,
        "missed_deadlines": float(deadlines),
    }

    sub_col, _ = st.columns([1.5, 3])
    with sub_col:
        predict_clicked = st.button(
            "Run Custom Assessment",
            type="primary",
            key="custom_predict_btn",
            width="stretch",
        )

# Evaluation Execution
if predict_clicked and feature_values:
    try:
        build_feature_frame(feature_values)
        with st.spinner("Analyzing profile & calculating TreeSHAP contributions..."):
            result = run_prediction(
                feature_values,
                selected_student_id,
                database_ready,
                student_identity=(
                    {
                        "student_code": selected_student["student_code"],
                        "full_name": selected_student["full_name"],
                    }
                    if input_mode == "Stored student record"
                    and selected_student.get("student_code")
                    and selected_student.get("full_name")
                    else None
                ),
            )
        st.session_state["active_assessment_mode"] = input_mode
    except Exception as error:
        st.error(f"Assessment error: {error}")
        result = None

    if result is not None:
        st.divider()
        display_assessment_result(result)

        st.subheader("TreeSHAP Feature Contributions")
        st.caption(
            "Attribution waterfall showing how each academic dimension shifts raw model output from baseline to the final classification."
        )

        contribution_frame = pd.DataFrame(result["shap_contributions"])
        contribution_frame["Feature"] = contribution_frame["feature_name"].str.replace(
            "_", " ", regex=False
        ).str.capitalize()
        
        waterfall_frame = contribution_frame.sort_values(
            "absolute_contribution",
            ascending=True,
        ).copy()
        
        cumulative_output = result["shap_base_value"]
        start_values = []
        end_values = []
        for contribution in waterfall_frame["shap_contribution"]:
            start_values.append(cumulative_output)
            cumulative_output += float(contribution)
            end_values.append(cumulative_output)
        waterfall_frame["start_output"] = start_values
        waterfall_frame["end_output"] = end_values

        chart = (
            alt.Chart(waterfall_frame)
            .mark_bar(cornerRadiusEnd=4, cornerRadius=4)
            .encode(
                x=alt.X("start_output:Q", title="Predicted Class Model Output"),
                x2="end_output:Q",
                y=alt.Y("Feature:N", sort=waterfall_frame["Feature"].tolist(), title=None),
                color=alt.Color(
                    "contribution_direction:N",
                    scale=alt.Scale(
                        domain=["positive", "negative"],
                        range=["#2E7D5B", "#E11D48"],
                    ),
                    legend=alt.Legend(title="Direction", orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("Feature:N"),
                    alt.Tooltip("feature_value:Q", title="Feature Value"),
                    alt.Tooltip("shap_contribution:Q", title="SHAP Weight", format="+.4f"),
                ],
            )
            .properties(height=230)
        )
        st.altair_chart(chart, width="stretch")

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.metric("SHAP Baseline Output", f"{result['shap_base_value']:.4f}", border=True)
        with f_col2:
            st.metric("Net Model Output", f"{result['shap_model_output']:.4f}", border=True)

        st.dataframe(
            contribution_frame.sort_values("absolute_contribution", ascending=False)[
                ["Feature", "feature_value", "shap_contribution", "contribution_direction"]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "feature_value": st.column_config.NumberColumn("Input Value", format="%.2f"),
                "shap_contribution": st.column_config.NumberColumn("SHAP Attribution", format="%+.4f"),
                "contribution_direction": st.column_config.TextColumn("Direction"),
            },
        )

# Retain previously active assessment if user revisits
active = st.session_state.get("active_assessment")
if active and not predict_clicked:
    if st.session_state.get("active_assessment_mode") != input_mode:
        st.session_state["active_assessment"] = None
        clear_conversation_for_new_context(f"input-mode:{input_mode}")
        active = None
    elif (
        input_mode == "Stored student record"
        and selected_student_id is not None
        and active.get("student_id") != selected_student_id
    ):
        st.session_state["active_assessment"] = None
        clear_conversation_for_new_context(f"selected-record:{selected_student_id}")
        active = None
    if active:
        st.divider()
        display_assessment_result(active)

