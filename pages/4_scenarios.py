import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.anova import fmt_p, run_all_anova
from src.models import FORMULA, make_features, smf
from src.simulate import cumulative, simulate


def load(name):
    for folder in ("processed", "sample"):
        path = ROOT_DIR / "data" / folder / name
        if path.exists():
            if folder == "sample":
                st.warning(f"{name}: тестові дані, не для висновків у звіті.")
            return pd.read_csv(path, parse_dates=["date"])
    st.error(f"Не знайдено {name} у data/processed або data/sample.")
    return None


def show_anova():
    prices = load("prices.csv")
    if prices is None:
        return
    factor = st.radio("Фактор:", ["Категорії товарів", "Місяці року (сезонність)"],
                      horizontal=True)
    group = "category" if factor == "Категорії товарів" else "month"
    data, res = run_all_anova(prices)[group]
    if res is None:
        st.info("Замало даних: потрібні щонайменше 3 значення в кожній групі "
                "(для сезонності це щонайменше 3 роки).")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("F-статистика", f"{res['f_stat']:.3f}".replace(".", ","))
    c2.metric("p, ANOVA", fmt_p(res["anova_p"]))
    c3.metric("p, Краскела–Уолліса", fmt_p(res["kruskal_p"]))
    c4.metric("p, Левена", fmt_p(res["levene_p"]))

    normal = (res["shapiro_df"]["Нормальний розподіл"] == "Так").all()
    classic = normal and res["levene_p"] > 0.05
    if not classic:
        st.info("Припущення ANOVA порушені, тому висновок за критерієм Краскела–Уолліса.")
    p = res["anova_p"] if classic else res["kruskal_p"]
    ptxt = "p < 0,001" if p < 0.001 else f"p = {fmt_p(p)}"
    if p < 0.05:
        st.success(f"{ptxt}: відмінності між групами значущі (поріг 0,05).")
    else:
        st.warning(f"{ptxt}: значущих відмінностей не виявлено (поріг 0,05).")

    fig = px.box(data, x=group, y="pct_change", points="all",
                 labels={group: "Категорія товарів" if group == "category" else "Місяць року",
                         "pct_change": "Місячна зміна ціни, %"})
    fig.update_xaxes(type="category")
    st.plotly_chart(fig)
    left, right = st.columns(2)
    left.dataframe(res["summary_df"], hide_index=True)
    right.dataframe(res["shapiro_df"], hide_index=True)
    with st.expander("Тест Тьюкі HSD"):
        st.dataframe(res["tukey_df"], hide_index=True)


def show_simulation():
    monthly = load("monthly.csv")
    if monthly is None:
        return
    history = make_features(monthly)
    model = smf.ols(FORMULA, data=history).fit()

    shock = st.slider("Зміна курсу долара у 1-му місяці, %", -5, 30, 5)
    limit = st.slider("Поріг накопиченої інфляції за 6 місяців, %", 1.0, 25.0, 8.0, 0.5)

    rows = []
    for name, value in [("Стабільний курс", 0), ("Подорожчання +20%", 20),
                        (f"Обраний {shock:+d}%", shock)]:
        paths = simulate(model, history, [value, 0, 0, 0, 0, 0])
        total = cumulative(paths)
        low, mid, high = np.quantile(total, [0.05, 0.5, 0.95])
        rows.append({"Сценарій": name, "5%": low, "Медіана": mid, "95%": high,
                     "Ймовірність > порогу, %": (total > limit).mean() * 100})
    st.dataframe(pd.DataFrame(rows).round(1), hide_index=True)

    # paths тут належить обраному сценарію (останньому в циклі)
    growth = (np.cumprod(1 + paths / 100, axis=1) - 1) * 100
    q = np.quantile(growth, [0.05, 0.5, 0.95], axis=0)
    months = list(range(1, 7))
    fig = go.Figure([
        go.Scatter(x=months, y=q[0], name="5%", line={"width": 0}),
        go.Scatter(x=months, y=q[2], name="95%", fill="tonexty", line={"width": 0}),
        go.Scatter(x=months, y=q[1], name="Медіана"),
    ])
    fig.update_layout(title="Обраний сценарій", xaxis_title="Місяць прогнозу",
                      yaxis_title="Накопичена інфляція, %")
    st.plotly_chart(fig)


st.set_page_config(page_title="ANOVA та сценарії інфляції", layout="wide")
st.title("Дисперсійний аналіз (ANOVA) та сценарії інфляції")
tab_anova, tab_mc = st.tabs(["1. ANOVA", "2. Монте-Карло"])
with tab_anova:
    show_anova()
with tab_mc:
    show_simulation()