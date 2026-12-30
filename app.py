import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import load_data, clean_data, engineer_features, encode_features
from recommendation import generate_recommendations
from analysis import (
    plot_performance_distribution, plot_department_performance,
    plot_correlation_heatmap, plot_resignation_by_department,
    plot_workload_vs_performance, plot_training_vs_performance,
    get_summary_stats
)

MODEL_DIR = "models"
sns.set_theme(style="whitegrid")

st.set_page_config(
    page_title="Employee Performance Analysis",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and cache cleaned + feature-engineered data."""
    df_raw = load_data()
    df = engineer_features(clean_data(df_raw))
    return df_raw, df


@st.cache_resource
def load_models():
    """Load and cache trained ML models."""
    perf = joblib.load(os.path.join(MODEL_DIR, "performance_model.pkl"))
    resign = joblib.load(os.path.join(MODEL_DIR, "resignation_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    return perf, resign, scaler


def predict_for_employee(df_encoded_row: pd.DataFrame, feature_cols: list[str]) -> tuple[float, float]:
    """Return predicted performance score and resignation probability."""
    perf_model, resign_model, _ = load_models()
    score = round(float(perf_model.predict(df_encoded_row[feature_cols])[0]), 2)
    prob = round(float(resign_model.predict_proba(df_encoded_row[feature_cols])[0][1]) * 100, 2)
    return score, prob


def show_overview(df: pd.DataFrame):
    """Render the Overview tab with KPI metrics and charts."""
    stats = get_summary_stats(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Employees", f"{stats['Total Employees']:,}")
    col2.metric("Avg Performance Score", stats["Avg Performance Score"])
    col3.metric("Avg Satisfaction Score", stats["Avg Satisfaction Score"])
    col4.metric("Resignation Rate", f"{stats['Resignation Rate (%)']}%")

    col5, col6, col7 = st.columns(3)
    col5.metric("Avg Training Hours", stats["Avg Training Hours"])
    col6.metric("Best Performing Dept", stats["Best Performing Dept"])
    col7.metric("Highest Resignation Dept", stats["Highest Resignation Dept"])

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Performance Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(x="Performance_Score", data=df, palette="Blues_d", ax=ax)
        ax.set_xlabel("Performance Score")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    with c2:
        st.subheader("Avg Performance by Department")
        fig, ax = plt.subplots(figsize=(7, 4))
        dept_avg = df.groupby("Department")["Performance_Score"].mean().sort_values()
        dept_avg.plot(kind="barh", color=sns.color_palette("viridis", len(dept_avg)), ax=ax)
        ax.set_xlabel("Avg Score")
        st.pyplot(fig)

    st.subheader("Feature Correlation Heatmap")
    num_cols = [
        "Age", "Years_At_Company", "Performance_Score", "Monthly_Salary",
        "Work_Hours_Per_Week", "Projects_Handled", "Overtime_Hours",
        "Sick_Days", "Training_Hours", "Promotions",
        "Employee_Satisfaction_Score", "Productivity_Index"
    ]
    num_cols = [c for c in num_cols if c in df.columns]
    fig, ax = plt.subplots(figsize=(13, 8))
    mask = np.triu(np.ones((len(num_cols), len(num_cols)), dtype=bool))
    sns.heatmap(df[num_cols].corr(), mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=0.5, ax=ax)
    st.pyplot(fig)


def show_resignation_analysis(df: pd.DataFrame):
    """Render the Resignation Analysis tab."""
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Resignation Rate by Department")
        fig, ax = plt.subplots(figsize=(8, 4))
        dept_resign = df.groupby("Department")["Resigned"].mean().sort_values() * 100
        dept_resign.plot(kind="barh", color="#F44336", ax=ax)
        ax.set_xlabel("Resignation Rate (%)")
        st.pyplot(fig)

    with c2:
        st.subheader("Resignation Rate by Performance Score")
        fig, ax = plt.subplots(figsize=(8, 4))
        perf_resign = df.groupby("Performance_Score")["Resigned"].mean() * 100
        perf_resign.plot(kind="bar", color=sns.color_palette("Reds", len(perf_resign)), ax=ax)
        ax.set_xlabel("Performance Score")
        ax.set_ylabel("Resignation Rate (%)")
        st.pyplot(fig)

    st.subheader("Satisfaction Score vs Performance")
    fig, ax = plt.subplots(figsize=(10, 5))
    sample = df.sample(min(3000, len(df)), random_state=42)
    sns.scatterplot(x="Employee_Satisfaction_Score", y="Performance_Score",
                    hue="Resigned", palette={0: "#4CAF50", 1: "#F44336"},
                    data=sample, alpha=0.5, ax=ax)
    ax.set_title("Satisfaction vs Performance (Red = Resigned)")
    st.pyplot(fig)


def show_employee_lookup(df: pd.DataFrame):
    """Render the Employee Lookup tab with predictions and recommendations."""
    emp_id = st.number_input("Enter Employee ID", min_value=1, max_value=int(df["Employee_ID"].max()), step=1)

    if st.button("Analyze Employee"):
        row = df[df["Employee_ID"] == emp_id]
        if row.empty:
            st.error(f"Employee ID {emp_id} not found.")
            return

        employee = row.iloc[0]

        st.subheader(f"Employee #{int(emp_id)} — {employee['Job_Title']} | {employee['Department']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Performance Score", employee["Performance_Score"])
        m2.metric("Satisfaction Score", round(employee["Employee_Satisfaction_Score"], 2))
        m3.metric("Years at Company", int(employee["Years_At_Company"]))
        m4.metric("Promotions", int(employee["Promotions"]))

        try:
            df_encoded, feature_cols = encode_features(row.copy(), fit=False)
            pred_score, resign_prob = predict_for_employee(df_encoded, feature_cols)

            st.divider()
            p1, p2 = st.columns(2)
            p1.metric("Predicted Performance Score", f"{pred_score} / 5")
            risk_label = "🔴 High Risk" if resign_prob >= 60 else "🟡 Medium Risk" if resign_prob >= 35 else "🟢 Low Risk"
            p2.metric("Resignation Probability", f"{resign_prob}%", delta=risk_label)
            st.info("ℹ️ This dataset is synthetically generated — predictions reflect learned patterns from the data as-is.")

        except Exception as e:
            st.warning(f"Prediction unavailable — train models first. ({e})")
            resign_prob = None

        st.divider()
        st.subheader("Improvement Recommendations")
        recs = generate_recommendations(employee, resign_prob=resign_prob)

        priority_colors = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
        for rec in recs:
            icon = priority_colors.get(rec["priority"], "⚪")
            with st.expander(f"{icon} [{rec['priority']}] {rec['area']}"):
                st.write(f"**Recommendation:** {rec['recommendation']}")
                st.write(f"**Reason:** {rec['reason']}")


def show_department_deep_dive(df: pd.DataFrame):
    """Render the Department Deep Dive tab."""
    departments = sorted(df["Department"].unique())
    selected = st.selectbox("Select Department", departments)
    dept_df = df[df["Department"] == selected]

    d1, d2, d3 = st.columns(3)
    d1.metric("Employees", len(dept_df))
    d2.metric("Avg Performance", round(dept_df["Performance_Score"].mean(), 2))
    d3.metric("Resignation Rate", f"{round(dept_df['Resigned'].mean() * 100, 2)}%")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Performance Score Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(x="Performance_Score", data=dept_df, palette="Blues_d", ax=ax)
        st.pyplot(fig)

    with c2:
        st.subheader("Salary Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        dept_df["Monthly_Salary"].plot(kind="hist", bins=20, color="#42A5F5", ax=ax)
        ax.set_xlabel("Monthly Salary")
        st.pyplot(fig)

    st.subheader("Training Hours vs Performance")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(x="Performance_Score", y="Training_Hours", data=dept_df, palette="Blues", ax=ax)
    st.pyplot(fig)


_, df = load_clean_data()

st.title("📊 Employee Performance Analysis & Improvement Recommendations")
st.caption("A Machine Learning Approach to HR Analytics")

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Overview",
    "📉 Resignation Analysis",
    "🔍 Employee Lookup",
    "🏢 Department Deep Dive"
])

with tab1:
    show_overview(df)

with tab2:
    show_resignation_analysis(df)

with tab3:
    show_employee_lookup(df)

with tab4:
    show_department_deep_dive(df)
