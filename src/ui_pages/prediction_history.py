"""Database-backed prediction history page."""

import altair as alt
import pandas as pd
import streamlit as st

from src import database
from src.ui_pages.common import (
    CLASS_COLORS,
    CLASS_NAMES,
    get_database_state,
    load_recent_history,
    load_student_history,
    page_header,
)


page_header(
    "Prediction Audit Logs",
    "Historical Assessment Directory",
    "Explore past model predictions, probability breakdowns, and recorded TreeSHAP features.",
)

database_ready, database_error = get_database_state()
if not database_ready:
    st.info(
        "Database is offline. Connect MySQL to persist and browse historical prediction trails.",
        icon=":material/database:",
    )
    st.stop()

try:
    history = load_recent_history(500)
except (database.DatabaseConnectionError, database.DatabaseOperationError) as error:
    st.error(f"Error loading records: {error}")
    st.stop()

if not history:
    st.info(
        "No historical predictions saved yet. Run assessments from the Assessment or What-if pages to populate this directory.",
        icon=":material/history:",
    )
    st.stop()

# Filter controls
f_col1, f_col2 = st.columns([1.5, 2])
with f_col1:
    category_filter = st.segmented_control(
        "Filter by Risk Level",
        options=["All", *CLASS_NAMES],
        default="All",
        key="history_cat_filter",
    )

filtered_history = [
    row
    for row in history
    if category_filter == "All" or row["predicted_category"] == category_filter
]

# Summary KPI counts
tot_h = len(filtered_history)
low_h = sum(1 for r in filtered_history if r["predicted_category"] == "Low Risk")
mod_h = sum(1 for r in filtered_history if r["predicted_category"] == "Moderate Risk")
high_h = sum(1 for r in filtered_history if r["predicted_category"] == "High Risk")

h_kpi1, h_kpi2, h_kpi3, h_kpi4 = st.columns(4)
with h_kpi1:
    st.metric("Filtered Records", f"{tot_h}", border=True)
with h_kpi2:
    st.metric("Low Risk", f"{low_h}", border=True)
with h_kpi3:
    st.metric("Moderate Risk", f"{mod_h}", border=True)
with h_kpi4:
    st.metric("High Risk", f"{high_h}", border=True)

st.write("")

history_frame = pd.DataFrame(
    [
        {
            "Prediction ID": row["prediction_id"],
            "Student": row["full_name"],
            "Student ID": row["student_code"],
            "Category": row["predicted_category"],
            "Low Risk": row["class_probabilities"]["Low Risk"],
            "Moderate Risk": row["class_probabilities"]["Moderate Risk"],
            "High Risk": row["class_probabilities"]["High Risk"],
            "Recorded at": str(row["predicted_at"])[:19],
        }
        for row in filtered_history
    ]
)

# Timeline Chart
if not history_frame.empty:
    timeline = history_frame.copy()
    timeline["Date"] = pd.to_datetime(timeline["Recorded at"]).dt.date
    timeline = (
        timeline.groupby(["Date", "Category"], as_index=False)
        .size()
        .rename(columns={"size": "Count"})
    )
    
    chart = (
        alt.Chart(timeline)
        .mark_area(opacity=0.65, interpolate="monotone")
        .encode(
            x=alt.X("Date:T", title="Date Recorded"),
            y=alt.Y("Count:Q", title="Assessments Evaluated", stack=True),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=CLASS_NAMES,
                    range=[CLASS_COLORS[c] for c in CLASS_NAMES],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Date:T", "Category:N", "Count:Q"],
        )
        .properties(height=200)
    )
    st.altair_chart(chart, width="stretch")

st.subheader("Logged Assessments Table")
st.dataframe(
    history_frame,
    width="stretch",
    hide_index=True,
    column_config={
        "Low Risk": st.column_config.NumberColumn(format="%.1%"),
        "Moderate Risk": st.column_config.NumberColumn(format="%.1%"),
        "High Risk": st.column_config.NumberColumn(format="%.1%"),
    },
)

# Inspection Drilldown
if filtered_history:
    st.write("")
    st.subheader("Deep-Dive Record Inspection")
    pred_map = {int(r["prediction_id"]): r for r in filtered_history}
    
    inspect_col, _ = st.columns([2, 1])
    with inspect_col:
        sel_id = st.selectbox(
            "Select assessment record to inspect",
            options=list(pred_map),
            format_func=lambda pid: (
                f"Record #{pid}  ·  {pred_map[pid]['full_name']} ({pred_map[pid]['student_code']})  ·  {pred_map[pid]['predicted_category']}"
            ),
            key="history_inspect_select",
        )
    
    rec = pred_map[sel_id]
    r_cat = rec["predicted_category"]
    b_cls = "low" if r_cat == "Low Risk" else "mod" if r_cat == "Moderate Risk" else "high"

    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.95) 100%); border: 1px solid #E2E8F0; border-radius: 0.85rem; padding: 1.1rem 1.4rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04); margin-bottom: 1.25rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.6rem;">
                <div>
                    <div style="font-size: 0.72rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Logged Assessment #{rec['prediction_id']}</div>
                    <div style="font-size: 1.2rem; font-weight: 800; color: #0F172A;">{rec['full_name']} · <span style="font-family: monospace; color: #3B82F6;">{rec['student_code']}</span></div>
                </div>
                <div>
                    <span class="risk-badge {b_cls}">{r_cat}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True):
        for c in CLASS_NAMES:
            p_val = rec["class_probabilities"][c]
            st.metric(c, f"{p_val:.1%}", border=True)

    selected = prediction_options[selected_prediction_id]
    try:
        student_history = load_student_history(int(selected["student_id"]))
    except (database.DatabaseConnectionError, database.DatabaseOperationError) as error:
        st.warning(f"Could not load this record's explanation evidence: {error}")
        student_history = []

    matching = [
        item
        for item in student_history
        if int(item["prediction_id"]) == int(selected_prediction_id)
    ]
    with st.container(border=True):
        st.subheader(f"Prediction #{selected_prediction_id}")
        st.write(
            f"**Student:** {selected['full_name']} · "
            f"**Student ID:** {selected['student_code']}"
        )
        st.write(f"**Category:** {selected['predicted_category']}")
        st.write(f"**Recorded:** {selected['predicted_at']}")
        probability_columns = st.columns(3)
        for column, category in zip(probability_columns, CLASS_NAMES):
            with column:
                st.metric(category, f"{selected['class_probabilities'][category]:.1%}")
        if matching:
            contribution_records = matching[0].get("shap_contributions")
            if contribution_records:
                st.markdown("#### Stored SHAP evidence")
                st.dataframe(
                    pd.DataFrame(contribution_records),
                    width="stretch",
                    hide_index=True,
                    alt="Stored per-feature SHAP evidence for this prediction.",
                )
            saved_answers = [
                item["qwen_explanation"]
                for item in matching
                if item.get("qwen_explanation")
            ]
            if saved_answers:
                st.markdown("#### Saved Qwen explanations")
                for answer in saved_answers:
                    st.markdown(answer)
            else:
                st.caption("No Qwen explanation has been saved for this prediction.")
