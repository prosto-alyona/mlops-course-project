from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Анализ предсказаний цен Airbnb", layout="wide")
st.title("Анализ предсказаний цен Airbnb")
st.markdown("Сравнение **базовой** и **новой** выборок по распределению предсказанной цены.")

DEFAULT_BASELINE = Path("data/baseline_predictions.csv")
DEFAULT_NEW = Path("data/new_predictions.csv")

st.sidebar.header("Загрузка данных")
baseline_file = st.sidebar.file_uploader("Загрузить базовую выборку (CSV)", type=["csv"])
new_file = st.sidebar.file_uploader("Загрузить новую выборку (CSV)", type=["csv"])

def load_csv(uploaded, fallback_path: Path) -> pd.DataFrame | None:
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if fallback_path.exists():
        return pd.read_csv(fallback_path)
    return None

df_base = load_csv(baseline_file, DEFAULT_BASELINE)
df_new = load_csv(new_file, DEFAULT_NEW)

if df_base is None or df_new is None:
    st.warning("Пожалуйста, загрузите оба CSV-файла с предсказаниями (базовый и новый).")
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

st.subheader("1. Сводные статистики")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Объектов в базовой выборке", f"{len(s_base)}")
col2.metric("Объектов в новой выборке", f"{len(s_new)}", delta=f"{len(s_new) - len(s_base)}")
col3.metric("Средняя цена (базовая)", f"{s_base.mean():.2f}")
col4.metric("Средняя цена (новая)", f"{s_new.mean():.2f}", delta=f"{s_new.mean() - s_base.mean():.2f}")

stats_df = pd.DataFrame({
    "Метрика": ["Количество", "Среднее (Mean)", "Медиана (50%)", "Станд. отклонение (Std)", "Минимум", "25% квантиль", "75% квантиль", "Максимум"],
    "Базовая выборка": [
        len(s_base),
        round(s_base.mean(), 2),
        round(s_base.median(), 2),
        round(s_base.std(), 2),
        round(s_base.min(), 2),
        round(s_base.quantile(0.25), 2),
        round(s_base.quantile(0.75), 2),
        round(s_base.max(), 2),
    ],
    "Новая выборка": [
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
stats_df["Разница (Новая - Базовая)"] = (stats_df["Новая выборка"] - stats_df["Базовая выборка"]).round(2)
st.dataframe(stats_df, use_container_width=True)

st.subheader("2. Визуализация сравнения распределений")
fig_col1, fig_col2 = st.columns(2)

with fig_col1:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    bins = np.histogram_bin_edges(pd.concat([s_base, s_new]), bins=25)
    ax1.hist(s_base, bins=bins, alpha=0.55, label="Базовая выборка", density=True)
    ax1.hist(s_new, bins=bins, alpha=0.55, label="Новая выборка", density=True)
    ax1.axvline(s_base.mean(), linestyle="--", linewidth=1.5, label=f"Среднее (базовая): {s_base.mean():.1f}")
    ax1.axvline(s_new.mean(), linestyle=":", linewidth=1.5, label=f"Среднее (новая): {s_new.mean():.1f}")
    ax1.set_title("Нормированная гистограмма предсказанных цен")
    ax1.set_xlabel("Предсказанная цена")
    ax1.set_ylabel("Плотность")
    ax1.legend()
    st.pyplot(fig1)

with fig_col2:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.boxplot([s_base, s_new], tick_labels=["Базовая выборка", "Новая выборка"], showfliers=False)
    ax2.set_title("Сравнение Boxplot (без выбросов)")
    ax2.set_ylabel("Предсказанная цена")
    st.pyplot(fig2)

if "room_type" in df_base.columns and "room_type" in df_new.columns:
    st.subheader("3. Средняя предсказанная цена по типу жилья")
    grouped = pd.DataFrame({
        "Базовая выборка": df_base.groupby("room_type")[pred_col_base].mean(),
        "Новая выборка": df_new.groupby("room_type")[pred_col_new].mean(),
    }).round(2)
    st.bar_chart(grouped)

with st.expander("Предпросмотр загруженных данных"):
    c1, c2 = st.columns(2)
    c1.write("**Базовая выборка (первые 10 строк)**")
    c1.dataframe(df_base.head(10))
    c2.write("**Новая выборка (первые 10 строк)**")
    c2.dataframe(df_new.head(10))
