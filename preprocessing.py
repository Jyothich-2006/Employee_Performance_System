import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

DATA_PATH = "dataset/Employee_Data.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

CATEGORICAL_COLS = ["Department", "Gender", "Job_Title", "Education_Level"]
DROP_COLS        = ["Performance_Score", "Employee_Satisfaction_Score", "Monthly_Salary", "Hire_Date"]


def load_data() -> pd.DataFrame:
    """Load raw employee CSV."""
    return pd.read_csv(DATA_PATH)


def compute_performance_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive a 1–5 performance score purely from behavioral metrics.

    Scoring logic (100-point scale, then mapped to 1–5):
      Training_Hours        : 0–25 pts  (more = better, capped at 80 h)
      Projects_Handled      : 0–25 pts  (more = better, capped at 50)
      Promotions            : 0–20 pts  (any promotion = strong signal)
      Overtime_Hours        : 0–15 pts  (moderate overtime rewarded, excess penalised)
      Sick_Days             : 0–10 pts  (fewer = better)
      Work_Hours_Per_Week   : 0–5  pts  (40–50 h sweet spot)
    """
    df = df.copy()

    training_score   = (df["Training_Hours"].clip(0, 80) / 80) * 25
    project_score    = (df["Projects_Handled"].clip(0, 50) / 50) * 25
    promotion_score  = df["Promotions"].clip(0, 3).map({0: 0, 1: 10, 2: 16, 3: 20}).fillna(20)
    overtime_score   = np.where(
        df["Overtime_Hours"] <= 20,
        (df["Overtime_Hours"] / 20) * 15,
        15 - ((df["Overtime_Hours"] - 20).clip(0, 20) / 20) * 10
    )
    sick_score       = ((1 - df["Sick_Days"].clip(0, 20) / 20)) * 10
    hours            = df["Work_Hours_Per_Week"]
    work_score       = np.where((hours >= 40) & (hours <= 50), 5,
                       np.where(hours < 40, (hours / 40) * 5, 5 - ((hours - 50).clip(0, 20) / 20) * 5))

    raw = training_score + project_score + promotion_score + overtime_score + sick_score + work_score
    df["Computed_Score"] = pd.cut(raw, bins=[0, 35, 50, 65, 80, 101],
                                   labels=[1, 2, 3, 4, 5]).astype(int)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove nulls, fix types, drop leaky and irrelevant columns."""
    df = df.copy()
    df["Resigned"] = df["Resigned"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)
    df.drop(columns=DROP_COLS, inplace=True, errors="ignore")

    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived ratio features."""
    df = df.copy()
    df["Productivity_Index"]    = df["Projects_Handled"] / (df["Work_Hours_Per_Week"] + 1)
    df["Training_Per_Project"]  = df["Training_Hours"]   / (df["Projects_Handled"] + 1)
    df["Overtime_Ratio"]        = df["Overtime_Hours"]   / (df["Work_Hours_Per_Week"] + 1)
    return df


def encode_features(df: pd.DataFrame, fit: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Label-encode categoricals, scale numerics. Returns encoded df and feature column list."""
    df = df.copy()

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        path = os.path.join(MODEL_DIR, f"le_{col}.pkl")
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            joblib.dump(le, path)
        else:
            le = joblib.load(path)
            df[col] = le.transform(df[col].astype(str))

    drop = ["Employee_ID", "Resigned", "Computed_Score"]
    feature_cols = [c for c in df.columns if c not in drop]

    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    if fit:
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        df[feature_cols] = scaler.transform(df[feature_cols])

    return df, feature_cols


def get_preprocessed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Full pipeline: load → score → clean → engineer → encode. Returns all stages + feature list."""
    df_raw      = load_data()
    df_scored   = compute_performance_score(df_raw)
    df_clean    = engineer_features(clean_data(df_scored))
    df_encoded, feature_cols = encode_features(df_clean, fit=True)
    return df_raw, df_clean, df_encoded, feature_cols
