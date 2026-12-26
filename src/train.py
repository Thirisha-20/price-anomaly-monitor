"""Train Isolation Forest, compare with a simple rule baseline, save model + report."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from features import FEATURES, build_features
from generate_data import generate

RULE_THRESHOLD = 0.30  # baseline: flag if price moves >30% from its 7-day median


def metrics(y, pred):
    return {
        "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 3),
    }


def main():
    df = build_features(generate())
    cutoff = df["date"].quantile(0.7)
    train, test = df[df["date"] <= cutoff], df[df["date"] > cutoff]

    model = make_pipeline(
        StandardScaler(),
        IsolationForest(n_estimators=200, contamination=0.03, random_state=42, n_jobs=-1),
    )
    model.fit(train[FEATURES])
    pred_ml = (model.predict(test[FEATURES]) == -1).astype(int)
    pred_rule = (test["dev_from_median"].abs() > RULE_THRESHOLD).astype(int)
    y = test["is_anomaly"].values

    report = {
        "test_rows": int(len(test)),
        "test_anomalies": int(y.sum()),
        "isolation_forest": metrics(y, pred_ml),
        "rule_baseline_30pct": metrics(y, pred_rule),
        "confusion_matrix_isolation_forest": confusion_matrix(y, pred_ml).tolist(),
    }
    # Recall per anomaly type
    t = test.assign(pred=pred_ml)
    report["recall_by_type_isolation_forest"] = {
        k: round(float(v["pred"].mean()), 3)
        for k, v in t[t.is_anomaly == 1].groupby("anomaly_type")
    }

    joblib.dump(model, "models_isolation_forest.joblib")  # saved in the folder you run from (src/)
    json.dump(report, open("report.json", "w"), indent=2)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    names = ["Precision", "Recall", "F1"]
    x = np.arange(3)
    ax.bar(x - 0.2, list(report["rule_baseline_30pct"].values()), 0.4, label="Rule baseline")
    ax.bar(x + 0.2, list(report["isolation_forest"].values()), 0.4, label="Isolation Forest")
    ax.set_xticks(x, names); ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Test-set comparison")
    fig.tight_layout(); fig.savefig("results.png", dpi=150)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
