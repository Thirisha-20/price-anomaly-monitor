"""Feature engineering for competitor price monitoring."""
import numpy as np
import pandas as pd

FEATURES = ["log_ratio", "dev_from_median", "day_change", "ratio_vs_category"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["product_id", "competitor", "date"]).reset_index(drop=True)
    g = df.groupby(["product_id", "competitor"])["competitor_price"]

    # Competitor price relative to our own price
    df["log_ratio"] = np.log(df["competitor_price"] / df["our_price"])
    # Deviation from that competitor's own recent history (past 7 days only, no leakage)
    hist_median = g.transform(lambda s: s.shift(1).rolling(7, min_periods=3).median())
    df["dev_from_median"] = df["competitor_price"] / hist_median - 1
    df["day_change"] = g.pct_change()
    # How unusual is this ratio vs other products in the same category on the same day
    cat_med = df.groupby(["category", "date"])["log_ratio"].transform("median")
    df["ratio_vs_category"] = df["log_ratio"] - cat_med

    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df
