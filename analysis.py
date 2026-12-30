import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from preprocessing import load_data, clean_data, engineer_features

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")


def save_fig(name: str) -> str:
    """Save the current matplotlib figure and return its path."""
    path = os.path.join(PLOT_DIR, f"{name}.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    return path


def plot_performance_distribution(df: pd.DataFrame) -> str:
    """Bar chart of Performance Score distribution."""
    plt.figure(figsize=(8, 5))
    sns.countplot(x="Performance_Score", hue="Performance_Score", data=df, palette="Blues_d", legend=False)
    plt.title("Performance Score Distribution")
    plt.xlabel("Performance Score")
    plt.ylabel("Count")
    return save_fig("performance_distribution")


def plot_department_performance(df: pd.DataFrame) -> str:
    """Average performance score per department."""
    dept_avg = df.groupby("Department")["Performance_Score"].mean().sort_values()
    plt.figure(figsize=(10, 5))
    dept_avg.plot(kind="barh", color=sns.color_palette("viridis", len(dept_avg)))
    plt.title("Avg Performance Score by Department")
    plt.xlabel("Average Score")
    return save_fig("department_performance")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Heatmap of numeric feature correlations."""
    num_cols = [
        "Age", "Years_At_Company", "Performance_Score", "Monthly_Salary",
        "Work_Hours_Per_Week", "Projects_Handled", "Overtime_Hours",
        "Sick_Days", "Training_Hours", "Promotions",
        "Employee_Satisfaction_Score", "Productivity_Index"
    ]
    num_cols = [c for c in num_cols if c in df.columns]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    plt.figure(figsize=(13, 9))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    return save_fig("correlation_heatmap")


def plot_resignation_by_department(df: pd.DataFrame) -> str:
    """Resignation rate per department as a horizontal bar chart."""
    dept_resign = df.groupby("Department")["Resigned"].mean().sort_values() * 100
    plt.figure(figsize=(10, 5))
    dept_resign.plot(kind="barh", color="#F44336")
    plt.title("Resignation Rate by Department (%)")
    plt.xlabel("Resignation Rate (%)")
    return save_fig("resignation_by_department")


def plot_workload_vs_performance(df: pd.DataFrame) -> str:
    """Box plot of weekly work hours across performance score levels."""
    plt.figure(figsize=(9, 5))
    sns.boxplot(x="Performance_Score", y="Work_Hours_Per_Week", hue="Performance_Score", data=df, palette="YlOrRd", legend=False)
    plt.title("Work Hours per Week by Performance Score")
    return save_fig("workload_vs_performance")


def plot_training_vs_performance(df: pd.DataFrame) -> str:
    """Box plot of training hours across performance score levels."""
    plt.figure(figsize=(9, 5))
    sns.boxplot(x="Performance_Score", y="Training_Hours", hue="Performance_Score", data=df, palette="Blues", legend=False)
    plt.title("Training Hours by Performance Score")
    return save_fig("training_vs_performance")


def get_summary_stats(df: pd.DataFrame) -> dict:
    """Return key summary statistics as a dictionary."""
    return {
        "Total Employees": len(df),
        "Avg Performance Score": round(df["Performance_Score"].mean(), 2),
        "Avg Satisfaction Score": round(df["Employee_Satisfaction_Score"].mean(), 2),
        "Resignation Rate (%)": round(df["Resigned"].mean() * 100, 2),
        "Avg Training Hours": round(df["Training_Hours"].mean(), 2),
        "Avg Work Hours/Week": round(df["Work_Hours_Per_Week"].mean(), 2),
        "Best Performing Dept": df.groupby("Department")["Performance_Score"].mean().idxmax(),
        "Highest Resignation Dept": df.groupby("Department")["Resigned"].mean().idxmax(),
    }


df = clean_data(load_data())
df = engineer_features(df)
print("Generating analysis plots...")
plot_performance_distribution(df)
plot_department_performance(df)
plot_correlation_heatmap(df)
plot_resignation_by_department(df)
plot_workload_vs_performance(df)
plot_training_vs_performance(df)
print("Summary Stats:")
for k, v in get_summary_stats(df).items():
    print(f"  {k}: {v}")
