import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

DATA_PATH = "dataset/Employee_Data.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

CATEGORICAL_COLS = ["Department", "Gender", "Job_Title", "Education_Level"]

# Monthly_Salary is directly derived from Performance_Score in this dataset — drop to prevent leakage
LEAKY_COLS = ["Monthly_Salary"]


def load_data() -> pd.DataFrame:
    """Load raw employee CSV data."""
    return pd.read_csv(DATA_PATH)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove nulls, fix types, and drop irrelevant columns."""
    df = df.copy()
    df["Resigned"] = df["Resigned"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)
    df.drop(columns=["Hire_Date"] + LEAKY_COLS, inplace=True, errors="ignore")

    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features relevant to performance analysis."""
    df = df.copy()
    df["Productivity_Index"] = df["Projects_Handled"] / (df["Work_Hours_Per_Week"] + 1)
    df["Overtime_Ratio"] = df["Overtime_Hours"] / (df["Work_Hours_Per_Week"] + 1)
    df["Training_Per_Project"] = df["Training_Hours"] / (df["Projects_Handled"] + 1)
    return df


def encode_features(df: pd.DataFrame, fit: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Encode categorical columns and scale numeric features."""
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

    df.drop(columns=["Employee_ID", "Performance_Category"], inplace=True, errors="ignore")
    feature_cols = [c for c in df.columns if c not in ["Performance_Score", "Resigned"]]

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
    """Full preprocessing pipeline. Returns raw, cleaned, encoded DataFrames and feature list."""
    df_raw = load_data()
    df_clean = engineer_features(clean_data(df_raw))
    df_encoded, feature_cols = encode_features(df_clean, fit=True)
    return df_raw, df_clean, df_encoded, feature_cols
