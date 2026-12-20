from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Airbnb Price Predictions Analysis", layout="wide")
st.title("Airbnb Price Predictions: Inference Analysis")
st.markdown("Comparison of **baseline** and **new** inference batches by predicted price distribution.")

DEFAULT_BASELINE = Path("data/baseline_predictions.csv")
DEFAULT_NEW = Path("data/new_predictions.csv")

st.sidebar.header("Data Input")
baseline_file = st.sidebar.file_uploader("Upload Baseline Predictions CSV", type=["csv"])
new_file = st.sidebar.file_uploader("Upload New Predictions CSV", type=["csv"])

def load_csv(uploaded, fallback_path: Path) -> pd.DataFrame | None:
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if fallback_path.exists():
        return pd.read_csv(fallback_path)
    return None

df_base = load_csv(baseline_file, DEFAULT_BASELINE)
df_new = load_csv(new_file, DEFAULT_NEW)

if df_base is None or df_new is None:
    st.warning("Please upload both Baseline and New CSV files with predictions.")
    st.stop()

def detect_pred_col(df: pd.DataFrame) -> str:
    for candidate in ("predicted_price", "prediction", "pred", "price"):
        if candidate in df.columns:
            return candidate
    num_cols = df.select_dtypes(include="number").columns.tolist()
    return num_cols[-1]

pred_col_base = detect_pred_col(df_base)
pred_col_new = detect_pred_col(df_new)

s_base = df_base[pred_col_base].dropna()
s_new = df_new[pred_col_new].dropna()

st.subheader("1. Summary Statistics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Baseline Objects", f"{len(s_base)}")
col2.metric("New Objects", f"{len(s_new)}", delta=f"{len(s_new) - len(s_base)}")
col3.metric("Baseline Mean Price", f"{s_base.mean():.2f}")
col4.metric("New Mean Price", f"{s_new.mean():.2f}", delta=f"{s_new.mean() - s_base.mean():.2f}")

stats_df = pd.DataFrame({
    "Metric": ["Count", "Mean", "Median (50%)", "Std Dev", "Min", "25% Quantile", "75% Quantile", "Max"],
    "Baseline Sample": [
        len(s_base),
        round(s_base.mean(), 2),
        round(s_base.median(), 2),
        round(s_base.std(), 2),
        round(s_base.min(), 2),
        round(s_base.quantile(0.25), 2),
        round(s_base.quantile(0.75), 2),
        round(s_base.max(), 2),
    ],
    "New Sample": [
        len(s_new),
        round(s_new.mean(), 2),
        round(s_new.median(), 2),
        round(s_new.std(), 2),
        round(s_new.min(), 2),
        round(s_new.quantile(0.25), 2),
        round(s_new.quantile(0.75), 2),
        round(s_new.max(), 2),
    ],
})
stats_df["Diff (New - Baseline)"] = (stats_df["New Sample"] - stats_df["Baseline Sample"]).round(2)
st.dataframe(stats_df, use_container_width=True)

st.subheader("2. Distribution Comparison Visualizations")
fig_col1, fig_col2 = st.columns(2)

with fig_col1:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    bins = np.histogram_bin_edges(pd.concat([s_base, s_new]), bins=25)
    ax1.hist(s_base, bins=bins, alpha=0.55, label="Baseline", density=True)
    ax1.hist(s_new, bins=bins, alpha=0.55, label="New", density=True)
    ax1.axvline(s_base.mean(), linestyle="--", linewidth=1.5, label=f"Baseline Mean ({s_base.mean():.1f})")
    ax1.axvline(s_new.mean(), linestyle=":", linewidth=1.5, label=f"New Mean ({s_new.mean():.1f})")
    ax1.set_title("Normalized Histogram of Predicted Prices")
    ax1.set_xlabel("Predicted Price")
    ax1.set_ylabel("Density")
    ax1.legend()
    st.pyplot(fig1)

with fig_col2:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.boxplot([s_base, s_new], tick_labels=["Baseline", "New"], showfliers=False)
    ax2.set_title("Boxplot Comparison (Without Outliers)")
    ax2.set_ylabel("Predicted Price")
    st.pyplot(fig2)

if "room_type" in df_base.columns and "room_type" in df_new.columns:
    st.subheader("3. Mean Predicted Price by Room Type")
    grouped = pd.DataFrame({
        "Baseline": df_base.groupby("room_type")[pred_col_base].mean(),
        "New": df_new.groupby("room_type")[pred_col_new].mean(),
    }).round(2)
    st.bar_chart(grouped)

with st.expander("Preview Uploaded Data"):
    c1, c2 = st.columns(2)
    c1.write("**Baseline Sample (first 10 rows)**")
    c1.dataframe(df_base.head(10))
    c2.write("**New Sample (first 10 rows)**")
    c2.dataframe(df_new.head(10))
