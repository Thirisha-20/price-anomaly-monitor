"""Reusable detection helper used by the Streamlit app."""
import joblib
import pandas as pd
from features import FEATURES, build_features


def detect(df: pd.DataFrame, model_path="models_isolation_forest.joblib") -> pd.DataFrame:
    model = joblib.load(model_path)
    feats = build_features(df)
    feats["anomaly_score"] = -model.score_samples(feats[FEATURES])  # higher = more unusual
    feats["flagged"] = (model.predict(feats[FEATURES]) == -1).astype(int)
    return feats
