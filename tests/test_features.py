import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from generate_data import generate
from features import build_features, FEATURES


def test_features_have_no_nans_and_expected_columns():
    df = build_features(generate(n_products=12, n_days=20, seed=1))
    assert not df[FEATURES].isna().any().any()
    assert set(FEATURES).issubset(df.columns)


def test_anomalies_are_injected_and_labelled():
    df = generate(n_products=12, n_days=20, seed=1)
    assert df["is_anomaly"].sum() > 0
    assert (df.loc[df.is_anomaly == 1, "anomaly_type"] != "").all()
