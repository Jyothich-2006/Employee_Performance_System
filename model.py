import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from preprocessing import get_preprocessed_data

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def train_resignation_model(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """
    Train a Random Forest classifier to predict employee resignation risk.
    Returns accuracy, AUC-ROC, classification report, and top feature importances.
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
        "model":    model,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "auc_roc":  round(roc_auc_score(y_test, y_prob), 4),
        "report":   classification_report(y_test, y_pred, zero_division=0),
        "feature_importance": pd.DataFrame({
            "Feature":    feature_cols,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False).head(10),
    }


def load_resignation_model() -> RandomForestClassifier:
    """Load the saved resignation model from disk."""
    return joblib.load(os.path.join(MODEL_DIR, "resignation_model.pkl"))


def predict_resignation(features: pd.DataFrame) -> float:
    """Return resignation probability (0–100) for one encoded employee row."""
    model = load_resignation_model()
    return round(float(model.predict_proba(features)[0][1]) * 100, 1)


def run_training():
    """Train the resignation model, save it, and print evaluation metrics."""
    _, _, df_encoded, feature_cols = get_preprocessed_data()

    print("Training Resignation Risk Model...")
    result = train_resignation_model(df_encoded, feature_cols)
    print(f"  Accuracy : {result['accuracy']}")
    print(f"  AUC-ROC  : {result['auc_roc']}")
    print(result["report"])
    print("  Top Features:")
    print(result["feature_importance"].to_string(index=False))
    print("\nModel saved to models/resignation_model.pkl")


run_training()
