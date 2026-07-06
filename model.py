import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib
import os

MODEL_PATH = "models/model.joblib"
FEATURE_COLUMNS = [
    "factory_temp",
    "factory_pressure",
    "process_variation_index",
    "field_failure_count",
    "days_since_last_return",
    "return_count",
]

def _prepare(df: pd.DataFrame):
    df = df.copy()
    # Fill NA and coerce types
    for c in FEATURE_COLUMNS:
        if c not in df.columns:
            df[c] = 0
    X = df[FEATURE_COLUMNS].astype(float)
    return X

def predict_df(df: pd.DataFrame):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Train a model first using /train.")
    model = joblib.load(MODEL_PATH)
    X = _prepare(df)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    out = df.reset_index(drop=True).copy()
    out["warranty_risk_score"] = probs
    out["warranty_risk_flag"] = preds
    return out

def train_from_df(df: pd.DataFrame):
    df = df.dropna(subset=["warranty_claim_flag"])
    X = _prepare(df)
    y = df["warranty_claim_flag"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    joblib.dump(clf, MODEL_PATH)
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }