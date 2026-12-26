"""Generate a SYNTHETIC competitor price-monitoring dataset with injected anomalies.

No real retailer data is used. Anomaly labels are known, so models can be evaluated.
"""
import numpy as np
import pandas as pd

CATEGORIES = ["Electronics", "Home", "Beauty", "Toys", "Grocery", "Fashion"]
COMPETITORS = ["CompA", "CompB", "CompC"]


def generate(n_products=200, n_days=60, anomaly_rate=0.03, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for pid in range(n_products):
        cat = CATEGORIES[pid % len(CATEGORIES)]
        base = float(np.exp(rng.normal(4.5, 0.8)))  # our base price
        for comp in COMPETITORS:
            offset = rng.normal(1.0, 0.05)  # competitor's usual price level vs ours
            walk = np.cumsum(rng.normal(0, 0.004, n_days))  # slow drift
            promo_start = rng.integers(10, n_days - 6) if rng.random() < 0.25 else None
            promo_depth = rng.uniform(0.65, 0.90)  # legitimate sale: 10-35% off for 5 days
            for d, date in enumerate(dates):
                our = base * (1 + 0.01 * np.sin(d / 7)) * (1 + rng.normal(0, 0.003))
                comp_price = base * offset * np.exp(walk[d]) * (1 + rng.normal(0, 0.02))
                if promo_start is not None and promo_start <= d < promo_start + 5:
                    comp_price *= promo_depth  # normal behaviour, NOT an anomaly
                rows.append((date, pid, cat, comp, round(our, 2), round(comp_price, 2)))
    df = pd.DataFrame(rows, columns=["date", "product_id", "category", "competitor", "our_price", "competitor_price"])

    # Inject anomalies (only after day 7 so rolling history exists)
    df["is_anomaly"] = 0
    df["anomaly_type"] = ""
    eligible = df.index[df["date"] >= dates[7]]
    n_anom = int(len(df) * anomaly_rate)
    chosen = rng.choice(eligible, size=n_anom, replace=False)
    types = rng.choice(["decimal_error", "flash_drop", "spike", "subtle_drop", "subtle_spike"], size=n_anom)
    for idx, t in zip(chosen, types):
        p = df.at[idx, "competitor_price"]
        if t == "decimal_error":
            p = p * rng.choice([10.0, 0.1])
        elif t == "flash_drop":
            p = p * rng.uniform(0.4, 0.6)
        elif t == "spike":
            p = p * rng.uniform(1.5, 2.0)
        elif t == "subtle_drop":
            p = p * rng.uniform(0.72, 0.88)
        else:
            p = p * rng.uniform(1.12, 1.30)
        df.at[idx, "competitor_price"] = round(p, 2)
        df.at[idx, "is_anomaly"] = 1
        df.at[idx, "anomaly_type"] = t
    return df


if __name__ == "__main__":
    out = generate()
    out.to_csv("data/competitor_prices.csv", index=False)
    print(f"Saved {len(out):,} rows, anomalies: {out.is_anomaly.sum():,}")
