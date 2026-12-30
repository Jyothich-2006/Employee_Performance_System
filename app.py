import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from preprocessing import load_data, clean_data, engineer_features, compute_performance_score
from recommendation import generate_recommendations

st.set_page_config(page_title="Employee Performance System", layout="wide", initial_sidebar_state="collapsed")

# ── Colour palette (from AGENTS.md) ──────────────────────────────────────────
C_BG        = "#171615"
C_HEADER    = "#1C1930"
C_SECTION   = "#211D35"
C_ACCENT    = "#4299DC"
C_PURPLE    = "#7055B8"
C_CARD      = "#FFFFFF"
C_TEXT      = "#17212F"
C_MUTED     = "#788293"
C_GOLD      = "#E6BB45"
C_GREEN     = "#42B883"
C_AMBER     = "#EBAA45"
C_ORANGE    = "#F28B45"
C_BORDER    = "#E5E7EB"
C_RED       = "#E05555"

st.markdown(f"""
<style>
    /* ── Page chrome ── */
    header[data-testid="stHeader"] {{ display: none; }}
    .stApp {{ background-color: {C_BG}; }}
    .block-container {{ padding: 1.2rem 2.2rem 2rem 2.2rem; max-width: 1200px; margin: auto; }}
    section[data-testid="stSidebar"] {{ display: none; }}

    /* ── App header ── */
    .app-header {{
        background: {C_HEADER};
        text-align: center;
        padding: 1.6rem 1rem 1.2rem 1rem;
        border-radius: 12px;
        margin-bottom: 0.8rem;
        border: 1px solid #2e2a4a;
    }}
    .app-header h1 {{
        color: #FFFFFF;
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: 3px;
        margin: 0;
        font-family: 'Segoe UI', sans-serif;
    }}
    .app-header p {{
        color: {C_MUTED};
        font-size: 0.95rem;
        margin: 0.4rem 0 0 0;
        letter-spacing: 1px;
    }}

    /* ── Nav buttons ── */
    div[data-testid="stHorizontalBlock"] > div > div > div > button {{
        background: {C_SECTION} !important;
        color: #FFFFFF !important;
        border: 1px solid #3a3560 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.6rem 1rem !important;
        transition: background 0.2s;
    }}
    div[data-testid="stHorizontalBlock"] > div > div > div > button:hover {{
        background: {C_PURPLE} !important;
        border-color: {C_PURPLE} !important;
    }}

    /* ── Section title bar ── */
    .sec-title {{
        background: {C_SECTION};
        color: #FFFFFF;
        padding: 0.55rem 1.1rem;
        font-size: 0.88rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        border-radius: 7px;
        margin: 1.4rem 0 1rem 0;
        border-left: 4px solid {C_ACCENT};
    }}

    /* ── KPI metric cards ── */
    .kpi-card {{
        background: {C_CARD};
        border: 1px solid {C_BORDER};
        border-left: 5px solid {C_ACCENT};
        border-radius: 10px;
        padding: 1.1rem 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.18);
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.72rem;
        color: {C_MUTED};
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }}
    .kpi-value {{
        font-size: 1.75rem;
        font-weight: 800;
        color: {C_TEXT};
        margin-top: 0.3rem;
        line-height: 1.1;
    }}
    .kpi-gold  {{ border-left-color: {C_GOLD}  !important; }}
    .kpi-green {{ border-left-color: {C_GREEN} !important; }}
    .kpi-red   {{ border-left-color: {C_RED}   !important; }}

    /* ── Chart container ── */
    .chart-box {{
        background: {C_CARD};
        border: 1px solid {C_BORDER};
        border-radius: 10px;
        padding: 1rem 1.2rem 0.8rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    }}
    .chart-title {{
        font-size: 0.85rem;
        font-weight: 700;
        color: {C_TEXT};
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 0.5rem;
    }}

    /* ── Employee info card ── */
    .emp-card {{
        background: {C_CARD};
        border: 1px solid {C_BORDER};
        border-left: 5px solid {C_ACCENT};
        border-radius: 10px;
        padding: 1.1rem 1.5rem;
        margin: 0.8rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    }}
    .emp-id   {{ font-size: 1.15rem; font-weight: 800; color: {C_TEXT}; }}
    .emp-meta {{ font-size: 0.88rem; color: {C_MUTED}; margin-top: 0.3rem; }}

    /* ── Recommendation cards ── */
    .rec-card {{
        border-radius: 9px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
        border-left: 5px solid;
        box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    }}
    .rec-critical {{ background: #FFF1F1; border-color: {C_RED};    }}
    .rec-high     {{ background: #FFF5EC; border-color: {C_ORANGE}; }}
    .rec-medium   {{ background: #FFFBEC; border-color: {C_AMBER};  }}
    .rec-low      {{ background: #F0FFF7; border-color: {C_GREEN};  }}
    .rec-area     {{ font-weight: 700; font-size: 0.92rem; color: {C_TEXT}; }}
    .rec-badge    {{ font-size: 0.75rem; font-weight: 600; padding: 0.1rem 0.5rem;
                     border-radius: 20px; margin-left: 0.4rem; vertical-align: middle; }}
    .badge-critical {{ background: {C_RED};    color: white; }}
    .badge-high     {{ background: {C_ORANGE}; color: white; }}
    .badge-medium   {{ background: {C_AMBER};  color: white; }}
    .badge-low      {{ background: {C_GREEN};  color: white; }}
    .rec-suggestion {{ font-size: 0.86rem; color: #2d3748; margin-top: 0.3rem; }}
    .rec-reason     {{ font-size: 0.81rem; color: {C_MUTED}; font-style: italic; margin-top: 0.2rem; }}

    /* ── Home option cards ── */
    .home-option {{
        background: {C_SECTION};
        border: 1px solid #3a3560;
        border-radius: 14px;
        padding: 2.4rem 2rem;
        text-align: center;
        cursor: pointer;
        transition: all 0.2s ease;
        box-shadow: 0 4px 16px rgba(0,0,0,0.3);
    }}
    .home-option:hover {{
        background: #2d2850;
        border-color: {C_ACCENT};
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(66,153,220,0.2);
    }}
    .home-option-icon  {{ font-size: 3rem; margin-bottom: 0.8rem; }}
    .home-option-title {{
        font-size: 1.15rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }}
    .home-option-desc  {{ font-size: 0.85rem; color: {C_MUTED}; line-height: 1.5; }}

    /* ── Home stat strip ── */
    .home-stat {{
        background: {C_HEADER};
        border: 1px solid #2e2a4a;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        text-align: center;
    }}
    .home-stat-val   {{ font-size: 1.5rem; font-weight: 800; color: #FFFFFF; }}
    .home-stat-label {{ font-size: 0.72rem; color: {C_MUTED}; text-transform: uppercase;
                        letter-spacing: 0.8px; margin-top: 0.2rem; }}

    /* ── Divider ── */
    .hdivider {{ border: none; border-top: 1px solid #2e2a4a; margin: 0.6rem 0 1.2rem 0; }}

    /* ── Footer ── */
    .footer {{
        text-align: center;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #2e2a4a;
        color: {C_MUTED};
        font-size: 0.85rem;
    }}

    /* ── Selectbox label ── */
    .stSelectbox label {{ color: #CCCCCC !important; font-size: 0.88rem !important; }}
    .stSelectbox div[data-baseweb="select"] > div {{
        background: {C_SECTION} !important;
        border-color: #3a3560 !important;
        color: white !important;
    }}
    .stNumberInput label {{ color: #CCCCCC !important; font-size: 0.88rem !important; }}
    .stNumberInput input {{
        background: {C_SECTION} !important;
        color: white !important;
        border-color: #3a3560 !important;
    }}
</style>
""", unsafe_allow_html=True)


# ── Matplotlib global style ───────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": C_CARD,
    "axes.facecolor":   C_CARD,
    "axes.edgecolor":   C_BORDER,
    "axes.labelcolor":  C_TEXT,
    "xtick.color":      C_MUTED,
    "ytick.color":      C_MUTED,
    "text.color":       C_TEXT,
    "axes.titlecolor":  C_TEXT,
    "axes.titlesize":   10,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "grid.color":       "#EEEEEE",
    "grid.linewidth":   0.5,
})


@st.cache_data
def get_data() -> pd.DataFrame:
    """Load, score, clean, and engineer features from raw CSV."""
    return engineer_features(clean_data(compute_performance_score(load_data())))


def predict_resignation(emp: pd.Series) -> float:
    """
    Estimate resignation risk (0–100) using rule-based behavioral signals.
    Returns a percentage risk score.
    """
    risk = 0.0
    if emp.get("Computed_Score", 3) <= 2:           risk += 25
    if emp.get("Overtime_Hours", 0) > 30:           risk += 20
    if emp.get("Sick_Days", 0) > 12:                risk += 15
    if emp.get("Years_At_Company", 0) >= 3 and emp.get("Promotions", 0) == 0: risk += 20
    if emp.get("Work_Hours_Per_Week", 0) > 52:      risk += 10
    if emp.get("Training_Hours", 0) < 10:           risk += 10
    return min(round(risk, 1), 100.0)


def score_label(score: int) -> str:
    """Return readable performance category for a 1–5 score."""
    return {1: "Poor Performance", 2: "Below Average", 3: "Average",
            4: "Good Performance", 5: "Excellent Performance"}.get(score, "—")


def score_color(score: int) -> str:
    """Return hex accent color for a 1–5 performance score."""
    return {1: C_RED, 2: C_ORANGE, 3: C_AMBER, 4: C_GREEN, 5: "#2E9E6B"}.get(score, C_MUTED)


def kpi(col, label: str, value: str, extra_class: str = "") -> None:
    """Render a single KPI metric card into a Streamlit column."""
    col.markdown(f"""
    <div class="kpi-card {extra_class}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
    </div>""", unsafe_allow_html=True)


def chart_wrap(title: str, fig) -> None:
    """Render a matplotlib figure inside a styled white chart box."""
    st.markdown(f'<div class="chart-box"><div class="chart-title">{title}</div>', unsafe_allow_html=True)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)
    plt.close(fig)


# ── App header ────────────────────────────────────────────────────────────────

st.markdown("""
<div class="app-header">
    <h1>📊 EMPLOYEE PERFORMANCE SYSTEM</h1>
    <p>Analyze &nbsp;•&nbsp; Predict &nbsp;•&nbsp; Improve</p>
</div>
""", unsafe_allow_html=True)

# ── Navigation ────────────────────────────────────────────────────────────────

if "page" not in st.session_state:
    st.session_state.page = "Home"

n1, n2, n3 = st.columns(3)
if n1.button("🏠  HOME",                use_container_width=True): st.session_state.page = "Home"
if n2.button("📊  ANALYSIS",            use_container_width=True): st.session_state.page = "Analysis"
if n3.button("🔍  PERFORMANCE PREDICTION", use_container_width=True): st.session_state.page = "Prediction"

st.markdown('<hr class="hdivider">', unsafe_allow_html=True)

page = st.session_state.page
df   = get_data()


# ══════════════════════════════════════════════════════════════════════════════
#  HOME  —  Central landing page
# ══════════════════════════════════════════════════════════════════════════════

if page == "Home":

    st.markdown(f"""
    <div style="text-align:center; padding: 2.5rem 1rem 1.5rem 1rem;">
        <div style="font-size:1rem; color:{C_ACCENT}; letter-spacing:2px; font-weight:600; text-transform:uppercase; margin-bottom:0.5rem;">
            WELCOME
        </div>
        <div style="font-size:1.5rem; font-weight:800; color:#FFFFFF; margin-bottom:0.8rem;">
            Employee Performance Analysis Dashboard
        </div>
        <div style="font-size:0.95rem; color:{C_MUTED}; max-width:520px; margin:0 auto; line-height:1.7;">
            Explore department insights and individual employee performance details.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown(f"""
        <div class="home-option">
            <div class="home-option-icon">📊</div>
            <div class="home-option-title">ANALYSIS OF DEPARTMENTS</div>
            <div class="home-option-desc">
                Explore department performance, employee distribution
                and department-level insights across the full dataset.
            </div>
        </div>""", unsafe_allow_html=True)
        st.markdown("<div style='margin-top:0.8rem'></div>", unsafe_allow_html=True)
        if st.button("EXPLORE  →", use_container_width=True, key="go_analysis"):
            st.session_state.page = "Analysis"
            st.rerun()

    with right:
        st.markdown(f"""
        <div class="home-option">
            <div class="home-option-icon">👤</div>
            <div class="home-option-title">EMPLOYEE PERFORMANCE</div>
            <div class="home-option-desc">
                Explore individual employee details, performance
                predictions and personalised recommendations.
            </div>
        </div>""", unsafe_allow_html=True)
        st.markdown("<div style='margin-top:0.8rem'></div>", unsafe_allow_html=True)
        if st.button("EXPLORE  →", use_container_width=True, key="go_prediction"):
            st.session_state.page = "Prediction"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Analysis":

    st.markdown('<div class="sec-title">ANALYSIS — DATASET OVERVIEW</div>', unsafe_allow_html=True)

    dept_options = ["All Departments"] + sorted(df["Department"].unique().tolist())
    selected = st.selectbox("Filter by Department", dept_options)
    fdf = df if selected == "All Departments" else df[df["Department"] == selected]

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Employees",        f"{len(fdf):,}")
    kpi(c2, "Avg Performance",  f"{fdf['Computed_Score'].mean():.2f} / 5", "kpi-gold")
    kpi(c3, "Avg Training Hrs", f"{fdf['Training_Hours'].mean():.0f} hrs")
    kpi(c4, "Resignation Rate", f"{fdf['Resigned'].mean()*100:.1f}%", "kpi-red")

    # Department-wise performance
    st.markdown('<div class="sec-title">DEPARTMENT-WISE PERFORMANCE</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        d = fdf.groupby("Department")["Computed_Score"].mean().sort_values()
        d.plot(kind="barh", ax=ax, color=C_ACCENT, edgecolor="white")
        ax.set_xlabel("Avg Performance Score")
        ax.axvline(d.mean(), color=C_GOLD, linewidth=1.3, linestyle="--", label="Avg")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        chart_wrap("AVG PERFORMANCE BY DEPARTMENT", fig)

    with c2:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        resign_dept = fdf.groupby("Department")["Resigned"].mean().sort_values() * 100
        resign_dept.plot(kind="barh", ax=ax, color=C_RED, edgecolor="white")
        ax.set_xlabel("Resignation Rate (%)")
        ax.spines[["top", "right"]].set_visible(False)
        chart_wrap("RESIGNATION RATE BY DEPARTMENT", fig)

    # Department employee count + score distribution
    st.markdown('<div class="sec-title">PERFORMANCE DISTRIBUTION</div>', unsafe_allow_html=True)

    score_colors = [C_RED, C_ORANGE, C_AMBER, C_GREEN, "#2E9E6B"]
    cat_labels   = ["Poor", "Below Avg", "Average", "Good", "Excellent"]

    c1, c2 = st.columns(2)
    with c1:
        counts = fdf["Computed_Score"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        bars = ax.bar(counts.index, counts.values, color=score_colors, edgecolor="white", width=0.6)
        ax.set_xlabel("Performance Score (1–5)")
        ax.set_ylabel("Number of Employees")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.spines[["top", "right"]].set_visible(False)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 60,
                    f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=7.5)
        chart_wrap("PERFORMANCE SCORE DISTRIBUTION", fig)

    with c2:
        dept_count = fdf["Department"].value_counts()
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        palette = [C_ACCENT, C_PURPLE, C_GOLD, C_GREEN, C_ORANGE, C_AMBER, C_RED]
        wedges, texts, autotexts = ax.pie(
            dept_count.values, labels=dept_count.index,
            autopct="%1.1f%%", startangle=140,
            colors=palette[:len(dept_count)],
            pctdistance=0.82, wedgeprops={"edgecolor": "white", "linewidth": 1.5}
        )
        for t in texts:     t.set_fontsize(8)
        for t in autotexts: t.set_fontsize(7.5); t.set_color("white")
        ax.axis("equal")
        chart_wrap("EMPLOYEE SHARE BY DEPARTMENT", fig)

    # Metric vs performance score
    st.markdown('<div class="sec-title">KEY METRICS VS PERFORMANCE SCORE</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        m = fdf.groupby("Computed_Score")["Training_Hours"].mean()
        ax.bar(m.index, m.values, color=score_colors, edgecolor="white", width=0.6)
        ax.set_xlabel("Performance Score")
        ax.set_ylabel("Avg Training Hours")
        ax.spines[["top", "right"]].set_visible(False)
        chart_wrap("TRAINING HOURS", fig)

    with c2:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        m = fdf.groupby("Computed_Score")["Projects_Handled"].mean()
        ax.bar(m.index, m.values, color=score_colors, edgecolor="white", width=0.6)
        ax.set_xlabel("Performance Score")
        ax.set_ylabel("Avg Projects")
        ax.spines[["top", "right"]].set_visible(False)
        chart_wrap("PROJECTS HANDLED", fig)

    with c3:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        m = fdf.groupby("Computed_Score")["Overtime_Hours"].mean()
        ax.bar(m.index, m.values, color=score_colors, edgecolor="white", width=0.6)
        ax.set_xlabel("Performance Score")
        ax.set_ylabel("Avg Overtime Hours")
        ax.spines[["top", "right"]].set_visible(False)
        chart_wrap("OVERTIME HOURS", fig)

    # Key findings
    st.markdown('<div class="sec-title">KEY FINDINGS</div>', unsafe_allow_html=True)

    top_dept   = fdf.groupby("Department")["Computed_Score"].mean().idxmax()
    worst_dept = fdf.groupby("Department")["Computed_Score"].mean().idxmin()
    high_resign= fdf.groupby("Department")["Resigned"].mean().idxmax()
    pct_poor   = round((fdf["Computed_Score"] <= 2).mean() * 100, 1)
    pct_good   = round((fdf["Computed_Score"] >= 4).mean() * 100, 1)

    for color, icon, text in [
        (C_GREEN,  "🏆", f"Best performing department: <strong>{top_dept}</strong>"),
        (C_ORANGE, "⚠️", f"Lowest performing department: <strong>{worst_dept}</strong>"),
        (C_RED,    "🚨", f"Highest resignation risk: <strong>{high_resign}</strong>"),
        (C_AMBER,  "📉", f"<strong>{pct_poor}%</strong> of employees score 2 or below — need improvement plans"),
        (C_ACCENT, "📈", f"<strong>{pct_good}%</strong> of employees score 4 or above — performing well"),
    ]:
        st.markdown(f"""
        <div style="background:{C_CARD};border-left:5px solid {color};border-radius:8px;
                    padding:0.75rem 1.1rem;margin-bottom:0.5rem;
                    box-shadow:0 1px 4px rgba(0,0,0,0.1)">
            <span style="font-size:0.9rem;color:{C_TEXT}">{icon} &nbsp; {text}</span>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PERFORMANCE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Prediction":

    st.markdown('<div class="sec-title">3. PREDICT EMPLOYEE PERFORMANCE</div>', unsafe_allow_html=True)

    emp_id = st.number_input(
        "Enter Employee ID",
        min_value=int(df["Employee_ID"].min()),
        max_value=int(df["Employee_ID"].max()),
        step=1,
        value=int(df["Employee_ID"].min()),
    )

    if st.button("🔍  PREDICT", use_container_width=False):
        row = df[df["Employee_ID"] == emp_id]
        if row.empty:
            st.error(f"Employee ID {int(emp_id)} not found in the dataset.")
        else:
            emp = row.iloc[0]

            # ── Employee Info Card ────────────────────────────────────────────
            st.markdown(f"""
            <div class="emp-card">
                <div class="emp-id">Employee #{int(emp['Employee_ID'])}</div>
                <div class="emp-meta">
                    {emp['Job_Title']} &nbsp;|&nbsp; {emp['Department']} &nbsp;|&nbsp;
                    {emp['Gender']} &nbsp;|&nbsp; Age {int(emp['Age'])} &nbsp;|&nbsp;
                    {emp['Education_Level']}
                </div>
            </div>""", unsafe_allow_html=True)

            # ── Computed performance score ────────────────────────────────────
            score       = int(emp["Computed_Score"])
            label       = score_label(score)
            s_color     = score_color(score)
            resign_prob = predict_resignation(emp)
            risk_label  = (
                "🔴 High Risk"   if resign_prob >= 65 else
                "🟡 Medium Risk" if resign_prob >= 40 else
                "🟢 Low Risk"
            )

            # ── Prediction result cards ───────────────────────────────────────
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"""
            <div class="kpi-card" style="border-left-color:{s_color}">
                <div class="kpi-label">Predicted Performance</div>
                <div class="kpi-value" style="color:{s_color}">{score} / 5</div>
            </div>""", unsafe_allow_html=True)
            c2.markdown(f"""
            <div class="kpi-card" style="border-left-color:{s_color}">
                <div class="kpi-label">Performance Category</div>
                <div class="kpi-value" style="color:{s_color};font-size:1.05rem;padding-top:0.35rem">{label}</div>
            </div>""", unsafe_allow_html=True)
            c3.markdown(f"""
            <div class="kpi-card" style="border-left-color:{C_ORANGE if resign_prob >= 40 else C_GREEN}">
                <div class="kpi-label">Resignation Probability</div>
                <div class="kpi-value">{resign_prob}%
                    <span style="display:block;font-size:0.78rem;font-weight:600;margin-top:0.15rem;
                                 color:{C_RED if resign_prob >= 65 else C_AMBER if resign_prob >= 40 else C_GREEN}">
                        {risk_label}
                    </span>
                </div>
            </div>""", unsafe_allow_html=True)

            # ── Performance details (8 metric cards, 2 rows) ──────────────────
            st.markdown('<div class="sec-title">PERFORMANCE DETAILS</div>', unsafe_allow_html=True)

            c1, c2, c3, c4 = st.columns(4)
            kpi(c1, "Years at Company", f"{int(emp['Years_At_Company'])}")
            kpi(c2, "Promotions",       f"{int(emp['Promotions'])}")
            kpi(c3, "Projects Handled", f"{int(emp['Projects_Handled'])}")
            kpi(c4, "Training Hours",   f"{int(emp['Training_Hours'])}")

            st.markdown("<div style='margin-top:0.8rem'></div>", unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            kpi(c1, "Work Hours / Week",    f"{int(emp['Work_Hours_Per_Week'])}")
            kpi(c2, "Overtime Hours",       f"{int(emp['Overtime_Hours'])}")
            kpi(c3, "Sick Days",            f"{int(emp['Sick_Days'])}")
            kpi(c4, "Remote Work Freq",     f"{int(emp['Remote_Work_Frequency'])}")

            # ── Recommendations ───────────────────────────────────────────────
            st.markdown('<div class="sec-title">4. EMPLOYEE RECOMMENDATIONS</div>', unsafe_allow_html=True)

            st.markdown(f"""
            <div style="color:{C_MUTED};font-size:0.88rem;margin-bottom:0.9rem">
                Employee #{int(emp['Employee_ID'])} &nbsp;·&nbsp;
                Performance Status: <strong style="color:{s_color}">{label}</strong> &nbsp;·&nbsp;
                Resignation Risk: <strong>{resign_prob}%</strong>
            </div>""", unsafe_allow_html=True)

            recs = generate_recommendations(emp, resign_prob=resign_prob)

            css_map   = {"Critical": "rec-critical", "High": "rec-high",
                         "Medium":   "rec-medium",   "Low":  "rec-low"}
            badge_map = {"Critical": "badge-critical", "High": "badge-high",
                         "Medium":   "badge-medium",   "Low":  "badge-low"}
            icon_map  = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}

            for rec in recs:
                css   = css_map.get(rec["priority"], "rec-low")
                badge = badge_map.get(rec["priority"], "badge-low")
                icon  = icon_map.get(rec["priority"], "⚪")
                st.markdown(f"""
                <div class="rec-card {css}">
                    <div class="rec-area">
                        {icon} {rec['area']}
                        <span class="rec-badge {badge}">{rec['priority']}</span>
                    </div>
                    <div class="rec-suggestion">→ {rec['recommendation']}</div>
                    <div class="rec-reason">Reason: {rec['reason']}</div>
                </div>""", unsafe_allow_html=True)


# ── Footer (all pages) ────────────────────────────────────────────────────────

st.markdown("""
<div class="footer">
    CH.V.L.Jyothi &nbsp;|&nbsp; 24B01A0523
</div>
""", unsafe_allow_html=True)
