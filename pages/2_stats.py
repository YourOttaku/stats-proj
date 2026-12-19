#Описова статистика, довірчі інтервали та закон розподілу (Сергій)
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.describe import (COLUMN_LABELS, DIST_LABELS, clean, describe,  # noqa: E402
                          describe_table, fit_by_category, fit_distributions,
                          monthly_aggregate, plot_box_by_category,
                          plot_hist_fits, plot_qq, summary_text)

st.set_page_config(page_title="Описова статистика", layout="wide")
st.title("Описова статистика та закон розподілу")
st.caption("Аналізуємо відсоткові зміни цін (pct_change), а не абсолютні ціни: "
           "ціни мають тренд і різні одиниці виміру.")


@st.cache_data(show_spinner=False)
def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(show_spinner="Рахуємо інтервали та бутстреп…")
def cached_table(df: pd.DataFrame, alpha: float, n_boot: int) -> pd.DataFrame:
    return describe_table(df, alpha=alpha, n_boot=n_boot)


@st.cache_data(show_spinner=False)
def cached_fit(values: pd.Series) -> dict:
    return fit_distributions(values)


#Дані
real = ROOT / "data" / "processed" / "prices.csv"
demo = ROOT / "data" / "sample" / "prices_demo.csv"
if real.exists():
    data = load(str(real))
elif demo.exists():
    data = load(str(demo))
    st.warning("Використовуються СИНТЕТИЧНІ демо-дані (data/sample/prices_demo.csv). "
               "Результати не можна вносити у звіт.")
else:
    st.error("Не знайдено data/processed/prices.csv. Дочекайтеся даних від Микити.")
    st.stop()

#Бічна панель
st.sidebar.header("Фільтри")
cats = sorted(data["category"].dropna().unique())
regs = sorted(data["region"].dropna().unique())
sel_cats = st.sidebar.multiselect("Категорії", cats, default=cats)
sel_regs = st.sidebar.multiselect("Області", regs, default=regs)
alpha = 1 - st.sidebar.select_slider("Рівень довіри", [0.90, 0.95, 0.99], value=0.95)
n_boot = st.sidebar.select_slider("Кількість бутстреп-вибірок", [500, 1000, 2000, 5000], value=1000)

df = data[data["category"].isin(sel_cats) & data["region"].isin(sel_regs)]
df = df.dropna(subset=["pct_change"])
if len(df) < 30:
    st.warning("Замало спостережень після фільтрації.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Спостережень", f"{len(df):,}".replace(",", "\u00a0"))
c2.metric("Період", f"{df['date'].min():%m.%Y} – {df['date'].max():%m.%Y}")
c3.metric("Рядів (ринок×товар)", df.groupby(["market", "product", "unit"]).ngroups)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Характеристики та ДІ", "Гістограма", "QQ-графіки", "Вибір закону", "Стійкість ДІ"])

#1) Таблиця
with tab1:
    table = cached_table(df, alpha, n_boot)
    st.dataframe(table.rename(columns=COLUMN_LABELS).style.format(precision=3),
                 use_container_width=True, hide_index=True)
    st.download_button("Завантажити CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "describe_table.csv", "text/csv")
    st.markdown(
        "**Як читати.** Інтервал для середнього — Стьюдента; для дисперсії — χ² "
        "(припускає нормальність) і, для порівняння, бутстреп; для асиметрії — "
        "бутстреп. Ексцес надлишковий (нормальний розподіл = 0). Якщо χ²-інтервал "
        "помітно відрізняється від бутстрепу, нормальність порушена.")
    st.pyplot(plot_box_by_category(df))

#2) Гістограма
scope = ["Усі"] + sorted(df["category"].unique())
with tab2:
    pick = st.selectbox("Вибірка", scope, key="hist_pick")
    x = df["pct_change"] if pick == "Усі" else df.loc[df["category"] == pick, "pct_change"]
    fit = cached_fit(x)
    st.pyplot(plot_hist_fits(x, fit, pick))

#3) QQ
with tab3:
    pick = st.selectbox("Вибірка", scope, key="qq_pick")
    x = df["pct_change"] if pick == "Усі" else df.loc[df["category"] == pick, "pct_change"]
    st.pyplot(plot_qq(x, cached_fit(x), pick))
    st.caption("Чим ближче точки до пунктирної діагоналі, тим краще закон описує дані. "
               "Відхилення на кінцях — важкі хвости.")

#4) Вибір закону
with tab4:
    fit_all = cached_fit(df["pct_change"])
    st.subheader("Усі товари")
    st.dataframe(fit_all["table"].drop(columns="dist").style.format(precision=3),
                 use_container_width=True, hide_index=True)
    st.info(summary_text(describe(df["pct_change"], alpha, n_boot), fit_all))
    st.caption("p-значення КС наближене: параметри оцінено за тією самою вибіркою, "
               "тому воно завищене. Порівнюйте статистику D та AIC, а не p.")
    st.subheader("За категоріями")
    st.dataframe(fit_by_category(df).style.format(precision=2),
                 use_container_width=True, hide_index=True)

#5) Стійкість
with tab5:
    st.markdown("Ринки й товари в межах одного місяця не є незалежними, тому класичні "
                "інтервали можуть бути **завузькими**. Перевірка: один ряд — медіана "
                "pct_change за місяць.")
    monthly = monthly_aggregate(df)
    d_raw = describe(df["pct_change"], alpha, n_boot)
    d_mon = describe(monthly, alpha, n_boot)
    cmp = pd.DataFrame({
        "Показник": ["n", "Середнє", "ДІ середнього (нижня)", "ДІ середнього (верхня)",
                     "Ст. відхилення", "Асиметрія"],
        "Усі рядки": [d_raw["n"], d_raw["mean"], d_raw["mean_ci_lo"], d_raw["mean_ci_hi"],
                      d_raw["std"], d_raw["skew"]],
        "Місячні медіани": [d_mon["n"], d_mon["mean"], d_mon["mean_ci_lo"],
                            d_mon["mean_ci_hi"], d_mon["std"], d_mon["skew"]],
    })
    st.dataframe(cmp.style.format({"Усі рядки": "{:.3f}", "Місячні медіани": "{:.3f}"}),
                 use_container_width=True, hide_index=True)
    st.line_chart(monthly.rename("Медіана pct_change, %"))