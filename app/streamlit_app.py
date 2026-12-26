import os, sys
import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from detect import detect  # noqa: E402

st.set_page_config(page_title="Price Anomaly Monitor", layout="wide")
st.title("Retail Price Anomaly Monitor")
st.caption("Flags suspicious competitor prices (decimal errors, flash drops, spikes) with Isolation Forest. Demo data is synthetic.")

upload = st.sidebar.file_uploader("Upload CSV", type="csv")
st.sidebar.markdown("Required columns: `date, product_id, category, competitor, our_price, competitor_price`")
path = upload if upload else os.path.join(ROOT, "data", "competitor_prices.csv")
raw = pd.read_csv(path)

required = {"date", "product_id", "category", "competitor", "our_price", "competitor_price"}
missing = required - set(raw.columns)
if missing:
    st.error(f"Missing columns: {', '.join(sorted(missing))}")
    st.stop()

res = detect(raw, os.path.join(ROOT, "src", "models_isolation_forest.joblib"))
flagged = res[res["flagged"] == 1].sort_values("anomaly_score", ascending=False)

c1, c2, c3 = st.columns(3)
c1.metric("Rows checked", f"{len(res):,}")
c2.metric("Flagged", f"{len(flagged):,}")
c3.metric("Flag rate", f"{len(flagged) / len(res):.1%}")

st.subheader("Flagged prices (most unusual first)")
cols = ["date", "product_id", "category", "competitor", "our_price", "competitor_price", "anomaly_score"]
st.dataframe(flagged[cols].head(500), width="stretch")
st.download_button("Download flagged CSV", flagged[cols].to_csv(index=False), "flagged_prices.csv")

st.subheader("Investigate a product")
pid = st.selectbox("Product ID", sorted(res["product_id"].unique()))
sub = res[res["product_id"] == pid]
chart = sub.pivot_table(index="date", columns="competitor", values="competitor_price")
chart["our_price"] = sub.groupby("date")["our_price"].first()
st.line_chart(chart)
st.write(sub[sub["flagged"] == 1][cols])
