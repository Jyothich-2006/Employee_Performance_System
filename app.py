import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import load_data, clean_data, engineer_features, compute_performance_score
from recommendation import generate_recommendations

st.set_page_config(page_title="Employee Performance System", layout="wide")

st.markdown("""
<style>
    header[data-testid="stHeader"] { display: none; }
    .block-container { padding: 1rem 2rem 2rem 2rem; }

    .top-banner {
        background: #1a1a2e;
        color: white;
        text-align: center;
        padding: 1.4rem 1rem 0.8rem 1rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }
    .top-banner h1 { font-size: 1.7rem; letter-spacing: 3px; margin: 0; }
    .top-banner p  { font-size: 0.95rem; color: #a0aec0; margin: 0.3rem 0 0 0; }

    .divider { border: none; border-top: 2px solid #1a1a2e; margin: 0.5rem 0 1.2rem 0; }

    .section-header {
        background: #1a1a2e;
        color: white;
        padding: 0.5rem 1rem;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 1px;
        border-radius: 6px;
        margin: 1.2rem 0 0.8rem 0;
    }

    .kpi-box {
        background: white;
        border-left: 5px solid #4299e1;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.07);
    }
    .kpi-label { font-size: 0.78rem; color: #718096; font-weight: 600; text-transform: uppercase; }
    .kpi-value { font-size: 1.7rem; font-weight: 800; color: #1a202c; margin-top: 0.2rem; }

    .emp-info-box {
        background: #f7fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #4299e1;
        border-radius: 8px;
        padding: 1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .emp-title { font-size: 1.15rem; font-weight: 800; color: #1a202c; }
    .emp-meta  { font-size: 0.88rem; color: #718096; margin-top: 0.2rem; }

    .rec-row { border-radius: 7px; padding: 0.8rem 1rem; margin-bottom: 0.6rem; border-left: 5px solid; }
    .rec-critical { background: #fff5f5; border-color: #fc8181; }
    .rec-high     { background: #fffaf0; border-color: #ed8936; }
    .rec-medium   { background: #fffff0; border-color: #ecc94b; }
    .rec-low      { background: #f0fff4; border-color: #68d391; }
    .rec-heading  { font-weight: 700; font-size: 0.92rem; color: #2d3748; }
    .rec-body     { font-size: 0.85rem; color: #4a5568; margin-top: 0.25rem; }
    .rec-reason   { font-size: 0.82rem; color: #718096; font-style: italic; }

    .footer-bar {
        text-align: center;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 2px solid #1a1a2e;
        color: #4a5568;
        font-size: 0.88rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_data() -> pd.DataFrame:
    """Load, score, clean, and engineer features. Returns the working DataFrame."""
    raw     = load_data()
    scored  = compute_performance_score(raw)
    cleaned = clean_data(scored)
    return engineer_features(cleaned)



def predict_resignation(emp: pd.Series) -> float:
    """
    Estimate resignation risk (0–100) from behavioral signals.
    Rule-based scoring used because synthetic datasets carry no real statistical signal for ML.
    """
    risk = 0.0

    if emp.get("Computed_Score", 3) <= 2:
        risk += 25
    if emp.get("Overtime_Hours", 0) > 30:
        risk += 20
    if emp.get("Sick_Days", 0) > 12:
        risk += 15
    if emp.get("Years_At_Company", 0) >= 3 and emp.get("Promotions", 0) == 0:
        risk += 20
    if emp.get("Work_Hours_Per_Week", 0) > 52:
        risk += 10
    if emp.get("Training_Hours", 0) < 10:
        risk += 10

    return min(round(risk, 1), 100.0)


def score_label(score: int) -> str:
    """Human-readable label for a 1–5 computed performance score."""
    return {1: "Poor Performance", 2: "Below Average", 3: "Average",
            4: "Good Performance", 5: "Excellent Performance"}.get(score, "—")


def score_color(score: int) -> str:
    """Hex color for a 1–5 performance score."""
    return {1: "#fc8181", 2: "#ed8936", 3: "#ecc94b",
            4: "#68d391", 5: "#38a169"}.get(score, "#a0aec0")


# ── Banner ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="top-banner">
  <h1>📊 EMPLOYEE PERFORMANCE SYSTEM</h1>
  <p>Analyze &nbsp;•&nbsp; Predict &nbsp;•&nbsp; Improve</p>
</div>
""", unsafe_allow_html=True)

# ── Navigation ────────────────────────────────────────────────────────────────

if "page" not in st.session_state:
    st.session_state.page = "Home"

c1, c2, c3 = st.columns(3)
if c1.button("🏠  HOME",           use_container_width=True): st.session_state.page = "Home"
if c2.button("📊  ANALYSIS",       use_container_width=True): st.session_state.page = "Analysis"
if c3.button("🔍  EMPLOYEE LOOKUP", use_container_width=True): st.session_state.page = "Lookup"

st.markdown('<hr class="divider">', unsafe_allow_html=True)

page = st.session_state.page
df   = get_data()


# ══════════════════════════════════════════════════════════════════════════════
#  HOME
# ══════════════════════════════════════════════════════════════════════════════

if page == "Home":

    st.markdown('<div class="section-header">1. OVERVIEW</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in [
        (c1, "Total Employees",        f"{len(df):,}"),
        (c2, "Avg Performance Score",  f"{df['Computed_Score'].mean():.1f} / 5"),
        (c3, "Avg Training Hours",     f"{df['Training_Hours'].mean():.0f} hrs"),
        (c4, "Resignation Rate",       f"{df['Resigned'].mean()*100:.1f}%"),
    ]:
        col.markdown(f"""
        <div class="kpi-box">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">2. PERFORMANCE ANALYSIS</div>', unsafe_allow_html=True)

    dept_avg   = df.groupby("Department")["Computed_Score"].mean().sort_values(ascending=False)
    dept_count = df["Department"].value_counts()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Performance Score by Department**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(dept_avg.index, dept_avg.values, color="#4299e1", edgecolor="white", width=0.5)
        ax.set_ylabel("Avg Score")
        ax.set_ylim(0, 5.5)
        ax.set_xticklabels(dept_avg.index, rotation=20, ha="right", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)

    with c2:
        st.markdown("**Department Share**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.pie(dept_count.values, labels=dept_count.index, autopct="%1.1f%%",
               startangle=140, colors=plt.cm.Set3.colors[:len(dept_count)])
        ax.axis("equal")
        st.pyplot(fig); plt.close(fig)

    st.markdown("**Performance Score Distribution (Trend)**")
    trend = df.groupby("Computed_Score").size().reset_index(name="Count")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(trend["Computed_Score"], trend["Count"], marker="o",
            linewidth=2.5, color="#4299e1", markersize=8)
    ax.fill_between(trend["Computed_Score"], trend["Count"], alpha=0.1, color="#4299e1")
    ax.set_xlabel("Computed Performance Score (1–5)")
    ax.set_ylabel("Number of Employees")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig); plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Analysis":

    st.markdown('<div class="section-header">PERFORMANCE ANALYSIS</div>', unsafe_allow_html=True)

    dept_options = ["All Departments"] + sorted(df["Department"].unique().tolist())
    selected = st.selectbox("Filter by Department", dept_options)
    fdf = df if selected == "All Departments" else df[df["Department"] == selected]

    c1, c2, c3 = st.columns(3)
    for col, label, value in [
        (c1, "Employees",        f"{len(fdf):,}"),
        (c2, "Avg Performance",  f"{fdf['Computed_Score'].mean():.2f} / 5"),
        (c3, "Resignation Rate", f"{fdf['Resigned'].mean()*100:.1f}%"),
    ]:
        col.markdown(f"""
        <div class="kpi-box">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Training Hours vs Performance Score**")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        m = fdf.groupby("Computed_Score")["Training_Hours"].mean()
        ax.bar(m.index, m.values, color="#4299e1", edgecolor="white", width=0.6)
        ax.set_xlabel("Performance Score"); ax.set_ylabel("Avg Training Hours")
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)

    with c2:
        st.markdown("**Overtime Hours vs Performance Score**")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        m = fdf.groupby("Computed_Score")["Overtime_Hours"].mean()
        ax.bar(m.index, m.values, color="#ed8936", edgecolor="white", width=0.6)
        ax.set_xlabel("Performance Score"); ax.set_ylabel("Avg Overtime Hours")
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Resignation Rate by Department**")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        r = fdf.groupby("Department")["Resigned"].mean().sort_values() * 100
        r.plot(kind="barh", ax=ax, color="#fc8181", edgecolor="white")
        ax.set_xlabel("Resignation Rate (%)")
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)

    with c2:
        st.markdown("**Projects Handled vs Performance Score**")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        m = fdf.groupby("Computed_Score")["Projects_Handled"].mean()
        ax.bar(m.index, m.values, color="#68d391", edgecolor="white", width=0.6)
        ax.set_xlabel("Performance Score"); ax.set_ylabel("Avg Projects Handled")
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION + RECOMMENDATIONS  (unified employee lookup)
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Lookup":

    st.markdown('<div class="section-header">3. PREDICT EMPLOYEE PERFORMANCE</div>', unsafe_allow_html=True)

    emp_id = st.number_input(
        "Enter Employee ID",
        min_value=int(df["Employee_ID"].min()),
        max_value=int(df["Employee_ID"].max()),
        step=1, value=int(df["Employee_ID"].min()),
    )

    if st.button("🔍  PREDICT", use_container_width=False):
        row = df[df["Employee_ID"] == emp_id]
        if row.empty:
            st.error(f"Employee ID {int(emp_id)} not found.")
        else:
            emp = row.iloc[0]

            st.markdown(f"""
            <div class="emp-info-box">
                <div class="emp-title">Employee #{int(emp['Employee_ID'])}</div>
                <div class="emp-meta">
                    {emp['Job_Title']} &nbsp;|&nbsp; {emp['Department']} &nbsp;|&nbsp;
                    {emp['Gender']} &nbsp;|&nbsp; Age {int(emp['Age'])} &nbsp;|&nbsp;
                    {emp['Education_Level']}
                </div>
            </div>""", unsafe_allow_html=True)

            # ── Computed Score ────────────────────────────────────────────────
            score  = int(emp["Computed_Score"])
            label  = score_label(score)
            color  = score_color(score)

            # ── Resignation Prediction (ML) ───────────────────────────────────
            try:
                resign_prob = predict_resignation(emp)
                risk_text = (
                    "🔴 High Risk"   if resign_prob >= 65 else
                    "🟡 Medium Risk" if resign_prob >= 40 else
                    "🟢 Low Risk"
                )
                resign_display = f"{resign_prob}%"
            except Exception as e:
                resign_prob    = None
                risk_text      = "Model not loaded"
                resign_display = "N/A"

            c1, c2, c3 = st.columns(3)
            c1.markdown(f"""
            <div class="kpi-box" style="border-color:{color}">
                <div class="kpi-label">Predicted Performance</div>
                <div class="kpi-value" style="color:{color}">{score} / 5</div>
            </div>""", unsafe_allow_html=True)
            c2.markdown(f"""
            <div class="kpi-box" style="border-color:{color}">
                <div class="kpi-label">Performance Category</div>
                <div class="kpi-value" style="color:{color};font-size:1rem;padding-top:0.3rem">{label}</div>
            </div>""", unsafe_allow_html=True)
            c3.markdown(f"""
            <div class="kpi-box">
                <div class="kpi-label">Resignation Probability</div>
                <div class="kpi-value">{resign_display}
                    <span style="font-size:0.8rem;display:block;margin-top:0.1rem">{risk_text}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            # ── Employee Stats ────────────────────────────────────────────────
            st.markdown('<div class="section-header">PERFORMANCE DETAILS</div>', unsafe_allow_html=True)

            c1, c2, c3, c4 = st.columns(4)
            for col, lbl, val in [
                (c1, "Years at Company",  f"{int(emp['Years_At_Company'])}"),
                (c2, "Promotions",        f"{int(emp['Promotions'])}"),
                (c3, "Projects Handled",  f"{int(emp['Projects_Handled'])}"),
                (c4, "Training Hours",    f"{int(emp['Training_Hours'])}"),
            ]:
                col.markdown(f"""
                <div class="kpi-box">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            for col, lbl, val in [
                (c1, "Work Hours/Week",   f"{int(emp['Work_Hours_Per_Week'])}"),
                (c2, "Overtime Hours",    f"{int(emp['Overtime_Hours'])}"),
                (c3, "Sick Days",         f"{int(emp['Sick_Days'])}"),
                (c4, "Remote Work Freq",  f"{int(emp['Remote_Work_Frequency'])}"),
            ]:
                col.markdown(f"""
                <div class="kpi-box">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                </div>""", unsafe_allow_html=True)

            # ── Recommendations ───────────────────────────────────────────────
            st.markdown('<div class="section-header">4. EMPLOYEE RECOMMENDATIONS</div>', unsafe_allow_html=True)

            st.markdown(f"""
            <div style="margin-bottom:0.8rem">
                <strong>Employee ID:</strong> {int(emp['Employee_ID'])} &nbsp;|&nbsp;
                <strong>Performance Status:</strong> {label}
            </div>""", unsafe_allow_html=True)

            recs = generate_recommendations(emp, resign_prob=resign_prob)
            css_map  = {"Critical": "rec-critical", "High": "rec-high",
                        "Medium":   "rec-medium",   "Low":  "rec-low"}
            icon_map = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}

            st.markdown("**Suggestions:**")
            for rec in recs:
                css  = css_map.get(rec["priority"], "rec-low")
                icon = icon_map.get(rec["priority"], "⚪")
                st.markdown(f"""
                <div class="rec-row {css}">
                    <div class="rec-heading">{icon} {rec['area']}
                        <span style="font-weight:400;font-size:0.82rem">[{rec['priority']}]</span>
                    </div>
                    <div class="rec-body">→ {rec['recommendation']}</div>
                    <div class="rec-reason">Reason: {rec['reason']}</div>
                </div>""", unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="footer-bar">
    CH.V.L.Jyothi &nbsp;|&nbsp; 24B01A0523
</div>
""", unsafe_allow_html=True)
