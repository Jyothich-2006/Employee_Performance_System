import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix

from preprocessing import get_preprocessed_data

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def train_performance_model(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """
    Train a Random Forest classifier to predict Performance Score (1–5).
    Treats performance as a 5-class classification problem.
    """
    X = df[feature_cols]
    y = df["Performance_Score"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    joblib.dump(model, os.path.join(MODEL_DIR, "performance_model.pkl"))
    return {
        "model": model,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "report": classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "feature_importance": pd.DataFrame({
            "Feature": feature_cols,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False).head(10)
    }


def train_resignation_model(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """
    Train a Random Forest classifier to predict resignation risk.
    Uses class_weight='balanced' to handle the ~90/10 class imbalance.
    """
    X = df[feature_cols]
    y = df["Resigned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    joblib.dump(model, os.path.join(MODEL_DIR, "resignation_model.pkl"))
    return {
        "model": model,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "auc_roc": round(roc_auc_score(y_test, y_prob), 4),
        "report": classification_report(y_test, y_pred, zero_division=0),
        "feature_importance": pd.DataFrame({
            "Feature": feature_cols,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False).head(10)
    }


def load_models() -> tuple:
    """Load saved performance and resignation models from disk."""
    perf = joblib.load(os.path.join(MODEL_DIR, "performance_model.pkl"))
    resign = joblib.load(os.path.join(MODEL_DIR, "resignation_model.pkl"))
    return perf, resign


def predict_employee(features: pd.DataFrame) -> tuple[int, float]:
    """
    Predict performance score class and resignation probability for one employee.

    Returns:
        Tuple of (predicted_performance_score, resignation_probability_percent)
    """
    perf_model, resign_model = load_models()
    score = int(perf_model.predict(features)[0])
    resign_prob = round(float(resign_model.predict_proba(features)[0][1]) * 100, 2)
    return score, resign_prob


def run_training():
    """Train both models, save them, and print evaluation metrics."""
    _, _, df_encoded, feature_cols = get_preprocessed_data()

    print("Training Performance Score Model (5-class classifier)...")
    p = train_performance_model(df_encoded, feature_cols)
    print(f"  Accuracy: {p['accuracy']}")
    print(p["report"])
    print("  Top Features:")
    print(p["feature_importance"].to_string(index=False))

    print("\nTraining Resignation Risk Model (binary classifier)...")
    r = train_resignation_model(df_encoded, feature_cols)
    print(f"  Accuracy: {r['accuracy']} | AUC-ROC: {r['auc_roc']}")
    print(r["report"])
    print("  Top Features:")
    print(r["feature_importance"].to_string(index=False))

    print("\nModels saved to /models/")


run_training()
