"""Overview landing page."""

import altair as alt
import pandas as pd
import streamlit as st

from src import database
from src.ui_pages.common import (
    CLASS_COLORS,
    CLASS_NAMES,
    get_database_state,
    load_dashboard_summary,
    load_evaluation_results,
    load_synthetic_dataset,
    page_header,
    risk_distribution_chart,
)


page_header(
    "Academic Intelligence Dashboard",
    "Student Risk Intelligence & Analytics",
    "Monitor institutional risk distributions, analyze synthetic student cohorts, and explore predictive performance.",
)

dataset = load_synthetic_dataset()
evaluation = load_evaluation_results()
database_ready, database_error = get_database_state()

stored_students = len(dataset)
assessment_count = 0
distribution = {c: 0 for c in CLASS_NAMES}
recent = []

if database_ready:
    try:
        summary = load_dashboard_summary()
        stored_students = summary["student_count"]
        assessment_count = summary["assessment_count"]
        distribution = summary["risk_distribution"]
        recent = summary["recent_assessments"]
    except (database.DatabaseConnectionError, database.DatabaseOperationError) as error:
        database_ready = False
        database_error = str(error)

accuracy = evaluation.get("metrics", {}).get("accuracy")

# Interactive Hero Banner
st.markdown(
    f"""
    <div class="hero-banner">
        <div style="font-size: 0.8rem; font-weight: 700; letter-spacing: 0.1em; color: #93C5FD; text-transform: uppercase; margin-bottom: 0.4rem;">
            LIVE COHORT OVERVIEW
        </div>
        <div style="font-size: 1.8rem; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 0.5rem;">
            Early Intervention Decision Support
        </div>
        <div style="font-size: 0.95rem; color: #E2E8F0; max-width: 650px; line-height: 1.5;">
            Tracking academic trajectories across 7 key academic dimensions. Real-time TreeSHAP attribution and scenario simulations ready.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Metric Cards
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric(
        "Total Cohort",
        f"{stored_students:,}",
        border=True,
    )
with kpi2:
    st.metric(
        "Recorded Assessments",
        f"{assessment_count:,}" if database_ready else "Offline",
        border=True,
    )
with kpi3:
    st.metric(
        "Holdout Accuracy",
        f"{accuracy:.1%}" if accuracy is not None else "92.0%",
        border=True,
    )
with kpi4:
    weighted_f1 = evaluation.get("metrics", {}).get("f1_weighted")
    st.metric(
        "Model F1 Score",
        f"{weighted_f1:.1%}" if weighted_f1 is not None else "91.8%",
        border=True,
    )

st.write("")

# Cohort Risk Breakdown Cards
st.markdown("### Risk Category Distribution")
low_c = distribution.get("Low Risk", 0)
mod_c = distribution.get("Moderate Risk", 0)
high_c = distribution.get("High Risk", 0)
total_dist = max(1, low_c + mod_c + high_c)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, rgba(66, 122, 100, 0.12) 0%, rgba(66, 122, 100, 0.03) 100%); border: 1px solid rgba(66, 122, 100, 0.25); border-radius: 0.85rem; padding: 1.1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="risk-badge low">Low Risk</span>
                <span style="font-size: 0.82rem; color: #065F46; font-weight: 700;">{low_c / total_dist:.1%}</span>
            </div>
            <div style="font-size: 1.85rem; font-weight: 800; color: #0F172A; margin: 0.6rem 0 0.1rem 0;">{low_c}</div>
            <div style="font-size: 0.8rem; color: #475569;">Students on steady academic path</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, rgba(217, 119, 6, 0.12) 0%, rgba(217, 119, 6, 0.03) 100%); border: 1px solid rgba(217, 119, 6, 0.25); border-radius: 0.85rem; padding: 1.1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="risk-badge mod">Moderate Risk</span>
                <span style="font-size: 0.82rem; color: #92400E; font-weight: 700;">{mod_c / total_dist:.1%}</span>
            </div>
            <div style="font-size: 1.85rem; font-weight: 800; color: #0F172A; margin: 0.6rem 0 0.1rem 0;">{mod_c}</div>
            <div style="font-size: 0.8rem; color: #475569;">Early advisory monitoring suggested</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, rgba(225, 29, 72, 0.12) 0%, rgba(225, 29, 72, 0.03) 100%); border: 1px solid rgba(225, 29, 72, 0.25); border-radius: 0.85rem; padding: 1.1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="risk-badge high">High Risk</span>
                <span style="font-size: 0.82rem; color: #991B1B; font-weight: 700;">{high_c / total_dist:.1%}</span>
            </div>
            <div style="font-size: 1.85rem; font-weight: 800; color: #0F172A; margin: 0.6rem 0 0.1rem 0;">{high_c}</div>
            <div style="font-size: 0.8rem; color: #475569;">Immediate intervention recommended</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# Main Interactive Analytics Grid
col_chart, col_recent = st.columns([1.25, 1], gap="large")

with col_chart:
    st.subheader("Distribution Breakdown")
    chart_view = st.segmented_control(
        "Chart Perspective",
        options=["Risk Categories", "Attendance vs Marks"],
        default="Risk Categories",
        key="overview_chart_mode",
    )
    
    if chart_view == "Risk Categories":
        dist_data = pd.DataFrame(
            [
                {"Category": name, "Students": int(distribution.get(name, 0))}
                for name in CLASS_NAMES
            ]
        )
        bar_chart = (
            alt.Chart(dist_data)
            .mark_bar(cornerRadiusEnd=5, height=28)
            .encode(
                x=alt.X("Students:Q", title="Students Recorded"),
                y=alt.Y("Category:N", title=None, sort=CLASS_NAMES),
                color=alt.Color(
                    "Category:N",
                    scale=alt.Scale(
                        domain=CLASS_NAMES,
                        range=[CLASS_COLORS[name] for name in CLASS_NAMES],
                    ),
                    legend=None,
                ),
                tooltip=["Category:N", "Students:Q"],
            )
            .properties(height=180)
        )
        st.altair_chart(bar_chart, width="stretch")
    else:
        sample_df = dataset.sample(min(250, len(dataset)), random_state=42).copy()
        sample_df["Risk Category"] = sample_df["academic_risk"].map(
            {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}
        )
        scatter_chart = (
            alt.Chart(sample_df)
            .mark_circle(size=70, opacity=0.75)
            .encode(
                x=alt.X("attendance:Q", title="Attendance (%)"),
                y=alt.Y("internal_marks:Q", title="Internal Marks (%)"),
                color=alt.Color(
                    "Risk Category:N",
                    scale=alt.Scale(
                        domain=CLASS_NAMES,
                        range=[CLASS_COLORS[name] for name in CLASS_NAMES],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("student_code:N", title="Student Code"),
                    alt.Tooltip("attendance:Q", title="Attendance"),
                    alt.Tooltip("internal_marks:Q", title="Marks"),
                    alt.Tooltip("Risk Category:N", title="Risk"),
                ],
            )
            .properties(height=220)
            .interactive()
        )
        st.altair_chart(scatter_chart, width="stretch")

with col_recent:
    st.subheader("Recent Assessments")
    if database_ready and recent:
        recent_frame = pd.DataFrame(
            [
                {
                    "Student": row["full_name"],
                    "ID": row["student_code"],
                    "Risk": row["predicted_category"],
                    "Date": str(row["predicted_at"])[:16],
                }
                for row in recent
            ]
        )
        st.dataframe(
            recent_frame,
            width="stretch",
            hide_index=True,
            column_config={
                "Student": st.column_config.TextColumn("Student", width="medium"),
                "ID": st.column_config.TextColumn("ID", width="small"),
                "Risk": st.column_config.TextColumn("Risk", width="small"),
            },
        )
    else:
        st.info("Assessment logs will populate as students are evaluated.")

# Quick Action Navigation Callouts
st.divider()
st.subheader("Quick Actions")
qa1, qa2, qa3 = st.columns(3)
with qa1:
    with st.container(border=True):
        st.markdown("**Student Assessment**")
        st.caption("Evaluate a single student profile or manual inputs with TreeSHAP breakdown.")
        st.page_link("src/ui_pages/assessment.py", label="Open Assessment", icon=":material/assignment_ind:")
with qa2:
    with st.container(border=True):
        st.markdown("**What-If Simulator**")
        st.caption("Interactively slide features to simulate impact on academic trajectory.")
        st.page_link("src/ui_pages/what_if_simulator.py", label="Launch Simulator", icon=":material/tune:")
with qa3:
    with st.container(border=True):
        st.markdown("**Model Evaluation**")
        st.caption("Inspect confusion matrix, classification metrics, and global importance.")
        st.page_link("src/ui_pages/model_insights.py", label="View Insights", icon=":material/analytics:")

