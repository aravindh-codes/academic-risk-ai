"""Multi-page Streamlit entry point for Academic Risk AI."""

import streamlit as st


st.set_page_config(
    page_title="Academic Risk AI",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --app-ink: #0F172A;
        --app-muted: #64748B;
        --app-border: #E2E8F0;
        --app-border-hover: #CBD5E1;
        --app-accent-start: #263B5B;
        --app-accent-end: #3D5A80;
        --grad-primary: linear-gradient(135deg, #263B5B 0%, #1A273D 100%);
        --grad-accent: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%);
        --grad-card: linear-gradient(180deg, rgba(255, 255, 255, 0.95) 0%, rgba(248, 250, 252, 0.9) 100%);
        --grad-low-risk: linear-gradient(135deg, rgba(46, 125, 91, 0.12) 0%, rgba(38, 97, 72, 0.04) 100%);
        --grad-mod-risk: linear-gradient(135deg, rgba(217, 119, 6, 0.12) 0%, rgba(180, 83, 9, 0.04) 100%);
        --grad-high-risk: linear-gradient(135deg, rgba(225, 29, 72, 0.12) 0%, rgba(159, 18, 57, 0.04) 100%);
        --glass-bg: rgba(255, 255, 255, 0.85);
        --glass-border: rgba(226, 232, 240, 0.8);
        --shadow-sm: 0 1px 3px 0 rgba(15, 23, 42, 0.06), 0 1px 2px -1px rgba(15, 23, 42, 0.06);
        --shadow-md: 0 4px 6px -1px rgba(15, 23, 42, 0.08), 0 2px 4px -2px rgba(15, 23, 42, 0.06);
        --shadow-lg: 0 10px 15px -3px rgba(15, 23, 42, 0.1), 0 4px 6px -4px rgba(15, 23, 42, 0.08);
        --shadow-glow: 0 0 20px -3px rgba(38, 59, 91, 0.25);
    }

    * {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Page background atmospheric subtle gradient */
    .stApp {
        background: radial-gradient(circle at 10% 10%, rgba(226, 232, 240, 0.6) 0%, rgba(241, 245, 249, 0.4) 50%, rgba(237, 242, 247, 0.8) 100%);
    }

    h1, h2, h3, h4 {
        color: var(--app-ink);
        letter-spacing: -0.03em;
        font-weight: 700;
    }

    /* Modern Glass Card Container */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--app-border) !important;
        border-radius: 1rem !important;
        background: var(--grad-card);
        backdrop-filter: blur(8px);
        box-shadow: var(--shadow-sm);
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: var(--app-border-hover) !important;
        box-shadow: var(--shadow-md);
    }

    /* Metric Card Modern Styling */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--app-border);
        border-radius: 0.85rem;
        padding: 0.85rem 1.1rem;
        box-shadow: var(--shadow-sm);
        transition: all 180ms ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: var(--shadow-md);
        border-color: #CBD5E1;
    }

    [data-testid="stMetricLabel"] p {
        color: var(--app-muted) !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    [data-testid="stMetricValue"] {
        color: var(--app-ink) !important;
        font-weight: 800 !important;
        font-size: 1.65rem !important;
        letter-spacing: -0.03em;
    }

    /* Buttons with Immersive Gradients */
    [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #263B5B 0%, #152238 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        border-radius: 0.65rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
        box-shadow: 0 4px 10px rgba(38, 59, 91, 0.28) !important;
        transition: all 160ms cubic-bezier(0.4, 0, 0.2, 1) !important;
    }

    [data-testid="stBaseButton-primary"]:hover {
        transform: translateY(-1px) scale(1.008);
        box-shadow: 0 6px 14px rgba(38, 59, 91, 0.38) !important;
    }

    [data-testid="stBaseButton-secondary"] {
        border-radius: 0.65rem !important;
        background: #FFFFFF !important;
        border: 1px solid var(--app-border) !important;
        font-weight: 600 !important;
        transition: all 140ms ease !important;
    }

    [data-testid="stBaseButton-secondary"]:hover {
        border-color: #94A3B8 !important;
        background: #F8FAFC !important;
        transform: translateY(-1px);
    }

    /* Modern Table & DataFrame styling */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--app-border) !important;
        border-radius: 0.75rem !important;
        box-shadow: var(--shadow-sm);
        background: #FFFFFF;
    }

    /* Segmented Control Pill Bar */
    div[data-baseweb="segmented-control"] {
        background: #E2E8F0 !important;
        border-radius: 0.7rem !important;
        padding: 3px !important;
    }

    /* Sidebar Luxury Palette */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #182230 0%, #0F172A 100%) !important;
        border-right: 1px solid #1E293B !important;
    }

    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #F8FAFC !important;
    }

    [data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
        border-radius: 0.6rem !important;
        margin: 2px 0 !important;
        transition: all 150ms ease !important;
        font-weight: 500;
        font-size: 1rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stSidebarNavLink"] p {
        font-size: 1rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
        background: rgba(255, 255, 255, 0.08) !important;
        transform: translateX(2px);
    }

    [data-testid="stSidebar"] [aria-current="page"] {
        background: linear-gradient(90deg, rgba(59, 130, 246, 0.22) 0%, rgba(59, 130, 246, 0.05) 100%) !important;
        border-left: 3px solid #60A5FA !important;
        font-weight: 600 !important;
    }

    /* Badges & Alert boxes */
    .risk-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.02em;
    }

    .risk-badge.low {
        background: rgba(16, 185, 129, 0.15);
        color: #065F46;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .risk-badge.mod {
        background: rgba(245, 158, 11, 0.15);
        color: #92400E;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }

    .risk-badge.high {
        background: rgba(239, 68, 68, 0.15);
        color: #991B1B;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }

    .hero-banner {
        background: linear-gradient(135deg, #1E293B 0%, #263B5B 50%, #152238 100%);
        border-radius: 1rem;
        padding: 1.5rem 1.8rem;
        color: #FFFFFF;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }

    .hero-banner::after {
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(59, 130, 246, 0.18) 0%, transparent 70%);
        pointer-events: none;
    }
    </style>
    """
)

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.5rem 0 1rem 0;">
            <div style="font-size: 0.72rem; letter-spacing: 0.12em; color: #94A3B8; font-weight: 700;">ACADEMIC INTELLIGENCE</div>
            <div style="font-size: 1.25rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">Risk Studio</div>
            <div style="font-size: 0.8rem; color: #64748B; margin-top: 2px;">Decision Support & Explainability</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

navigation = st.navigation(
    {
        "Workspace": [
            st.Page(
                "src/ui_pages/overview.py",
                title="Overview",
                icon=":material/dashboard:",
                default=True,
            ),
            st.Page(
                "src/ui_pages/assessment.py",
                title="Student assessment",
                icon=":material/assignment_ind:",
            ),
            st.Page(
                "src/ui_pages/what_if_simulator.py",
                title="What-if simulator",
                icon=":material/tune:",
            ),
            st.Page(
                "src/ui_pages/prediction_history.py",
                title="Prediction history",
                icon=":material/history:",
            ),
            st.Page(
                "src/ui_pages/model_insights.py",
                title="Model insights",
                icon=":material/analytics:",
            ),
        ],
    },
    position="sidebar",
    expanded=True,
)
navigation.run()

