# pages/3_models.py
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import load_processed
from src.models import (
    diagnostics,
    evaluate,
    fit_final_model,
    make_features,
    seasonal_comparison,
    structural_breaks_check,
)

# Базові продукти з різних груп: овочі, хліб, яйця, м'ясо, олія, цукор
PRODUCTS = [
    "Potatoes",
    "Bread (high grade flour)",
    "Eggs",
    "Meat (chicken, whole)",
    "Oil (sunflower)",
    "Sugar",
]

# Читабельні назви продуктів (тільки для відображення)
PRODUCT_NAMES = {
    "Potatoes": "Картопля",
    "Bread (high grade flour)": "Хліб (борошно вищого гатунку)",
    "Eggs": "Яйця",
    "Meat (chicken, whole)": "Курка (тушка)",
    "Oil (sunflower)": "Олія соняшникова",
    "Sugar": "Цукор",
}

# Читабельні назви змінних моделі (тільки для відображення)
TERM_NAMES = {
    "Intercept": "Вільний член",
    "cpi_l1": "Інфляція попереднього місяця",
    "usd_l1": "Зміна курсу, лаг 1 місяць",
    "usd_l2": "Зміна курсу, лаг 2 місяці",
    "shock_2015_03": "Шок: березень 2015",
    "shock_2022_03": "Шок: березень 2022",
}
MONTH_NAMES = {
    1: "січень", 2: "лютий", 3: "березень", 4: "квітень", 5: "травень", 6: "червень",
    7: "липень", 8: "серпень", 9: "вересень", 10: "жовтень", 11: "листопад", 12: "грудень",
}

# Одиниці виміру та області (тільки для відображення)
UNIT_NAMES = {"KG": "кг", "L": "л", "10 pcs": "10 шт."}
REGION_NAMES = {
    "Cherkaska": "Черкаська", "Chernihivska": "Чернігівська", "Chernivetska": "Чернівецька",
    "Dnipropetrovska": "Дніпропетровська", "Donetska": "Донецька",
    "Ivano-Frankivska": "Івано-Франківська", "Kharkivska": "Харківська",
    "Khersonska": "Херсонська", "Khmelnytska": "Хмельницька", "Kirovohradska": "Кіровоградська",
    "Kyiv": "Київ", "Kyivska": "Київська", "Luhanska": "Луганська", "Lvivska": "Львівська",
    "Mykolaivska": "Миколаївська", "Odeska": "Одеська", "Poltavska": "Полтавська",
    "Rivnenska": "Рівненська", "Sumska": "Сумська", "Ternopilska": "Тернопільська",
    "Vinnytska": "Вінницька", "Volynska": "Волинська", "Zakarpatska": "Закарпатська",
    "Zaporizka": "Запорізька", "Zhytomyrska": "Житомирська",
}

# Підписи осей і легенд на графіках
LABELS = {
    "date": "Дата",
    "cpi_mom": "Інфляція за місяць, %",
    "usd": "Курс долара, грн",
    "price": "Ціна, грн",
    "product_label": "Товар",
    "pct_change": "Зміна ціни, %",
    "region": "Область",
    "residual": "Залишок моделі, п.п.",
    "forecast_cpi_mom": "Прогноз інфляції, %",
}

st.set_page_config(page_title="Регресія та прогноз", layout="wide")
st.title("Динаміка цін, регресія та прогноз інфляції")


def pval_str(p):
    """p-значення без «0»: дуже малі показуємо як < 0.001."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def show_chart(fig):
    st.plotly_chart(fig, use_container_width=True)


def show_table(data, **kwargs):
    st.dataframe(data, width="stretch", **kwargs)


def pretty_term(name):
    if name in TERM_NAMES:
        return TERM_NAMES[name]
    m = re.match(r"C\(month\)\[T\.(\d+)\]", name)
    if m:
        return f"{MONTH_NAMES[int(m.group(1))].capitalize()} (порівняно з січнем)"
    return name


def coef_table(model):
    table = pd.DataFrame({"Коефіцієнт": model.params, "p-value": model.pvalues}).round(4)
    table.index = [pretty_term(i) for i in table.index]
    table.index.name = "Змінна"
    show_table(table.style.format({"Коефіцієнт": "{:.3f}", "p-value": pval_str}))
    st.caption("Сезонні змінні показують відмінність місяця від січня (базовий місяць).")


@st.cache_data
def load_data():
    prices, monthly, is_sample = load_processed()
    return prices, monthly, is_sample


df_prices, df, is_sample = load_data()
if is_sample:
    st.warning("Тестові дані, не для висновків у звіті.")
df_feat = make_features(df)

# 1. ДИНАМІКА
st.header("1. Динаміка продовольчої інфляції, курсу та цін")

col1, col2 = st.columns(2)
with col1:
    fig = px.line(df, x="date", y="cpi_mom", labels=LABELS,
                  title="Місячна продовольча інфляція, %")
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    show_chart(fig)
with col2:
    show_chart(px.line(df, x="date", y="usd", labels=LABELS,
                       title="Курс долара США (середній за місяць)"))

top = df.nlargest(3, "cpi_mom")
peaks_text = ", ".join(f"{d:%m.%Y} ({v:.1f}%)" for d, v in zip(top["date"], top["cpi_mom"]))
season = df.groupby(df["date"].dt.month)["cpi_mom"].mean()
st.markdown(
    f"- Найбільші місячні стрибки інфляції: {peaks_text}.\n"
    f"- Курс долара змінився з {df['usd'].iloc[0]:.1f} до {df['usd'].iloc[-1]:.1f} грн.\n"
    f"- У середньому найнижча інфляція в місяці № {season.idxmin()} ({season.min():.2f}%), "
    f"найвища в місяці № {season.idxmax()} ({season.max():.2f}%)."
)

st.subheader("Ціни основних продуктів та порівняння областей")
prod = (
    df_prices[df_prices["product"].isin(PRODUCTS)]
    .groupby(["date", "product", "unit"], as_index=False)["price"]
    .median()
)
unit_ua = prod["unit"].map(UNIT_NAMES).fillna(prod["unit"])
prod["product_label"] = prod["product"].map(PRODUCT_NAMES).fillna(prod["product"]) + " (" + unit_ua + ")"

top_regions = df_prices["region"].value_counts().head(8).index
regions = (
    df_prices[df_prices["region"].isin(top_regions)]
    .groupby(["date", "region"], as_index=False)["pct_change"]
    .median()
)

regions["region"] = regions["region"].map(REGION_NAMES).fillna(regions["region"])

col_p1, col_p2 = st.columns(2)
with col_p1:
    show_chart(px.line(prod, x="date", y="price", color="product_label", labels=LABELS,
                       title="Медіанна ціна, грн за вказану одиницю"))
with col_p2:
    fig = px.line(regions, x="date", y="pct_change", color="region", labels=LABELS,
                  title="Місячна зміна цін по областях (медіана), %")
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    show_chart(fig)
st.caption("Показано 8 областей із найбільшою кількістю спостережень.")

# 2. РЕГРЕСІЯ
st.header("2. Регресійна модель")
st.markdown(
    "Інфляція за місяць залежить від: інфляції попереднього місяця, зміни курсу долара "
    "за 1 і 2 місяці до цього та місяця року (сезонність).  \n"
    "Формула моделі: `cpi_mom ~ cpi_l1 + usd_l1 + usd_l2 + C(month)`"
)

horizon = st.slider("Горизонт тестування (місяців)", 6, 24, 12)
model, mae_model, mae_naive, train, test = evaluate(df_feat, horizon)
diag = diagnostics(model)

c1, c2, c3 = st.columns(3)
c1.metric("MAE моделі", f"{mae_model:.3f}")
c2.metric("MAE наївного прогнозу", f"{mae_naive:.3f}")
c3.metric("R² (train)", f"{diag['r2']:.3f}")
if mae_model < mae_naive:
    st.success(f"Модель краща за наївний прогноз на {mae_naive - mae_model:.3f} в.п. MAE")
else:
    st.warning("Модель не перевершує наївний прогноз")

mae_rolling, mae_season = seasonal_comparison(df_feat, horizon)
st.markdown(
    f"**Жорсткіша перевірка** (перенавчання щомісяця): MAE моделі **{mae_rolling:.3f}**, "
    f"середнього цього ж місяця за минулі роки **{mae_season:.3f}**."
)
if mae_season <= mae_rolling:
    st.warning("Сезонне середнє не гірше за модель: користь лагів і курсу на цьому тесті не підтверджена.")

st.subheader("Коефіцієнти моделі")
coef_table(model)

# 3. ДІАГНОСТИКА
st.header("3. Діагностика моделі та структурні злами")
c4, c5, c6 = st.columns(3)
c4.metric("Дарбін-Уотсон", f"{diag['dw']:.3f}")
c5.metric("Breusch-Pagan p-value", pval_str(diag["bp_pvalue"]))
c6.metric("Макс. VIF", f"{max(diag['vif'].values()):.2f}")

resid = pd.DataFrame({
    "date": train.loc[model.resid.index, "date"],
    "residual": model.resid,
})
fig = px.scatter(resid, x="date", y="residual", labels=LABELS, title="Залишки моделі за датою")
fig.add_hline(y=0, line_dash="dash", line_color="red")
show_chart(fig)

st.subheader("Структурні злами 2015 і 2022 років")
sb_df, peaks_model = structural_breaks_check(df_feat, horizon)
sb_view = sb_df.rename(columns={
    "usd_l1": "Коефіцієнт: зміна курсу, лаг 1",
    "p (usd_l1)": "p-value: зміна курсу, лаг 1",
    "N": "Спостережень",
    "MAE тесту": "MAE на тесті",
})
sb_view["Варіант"] = sb_view["Варіант"].str.replace("Даммі", "Дамі", regex=False)
show_table(
    sb_view.style.format(precision=3, na_rep="—",
                         formatter={"p-value: зміна курсу, лаг 1": pval_str}),
    hide_index=True,
)
base_row, peaks_row = sb_df.iloc[0], sb_df.iloc[1]
st.info(
    f"Після додавання дамі-змінних на березень 2015 і березень 2022 коефіцієнт впливу зміни курсу "
    f"(лаг 1 міс.) змінюється з {base_row['usd_l1']:.3f} до {peaks_row['usd_l1']:.3f} "
    f"(p-value: {pval_str(peaks_row['p (usd_l1)'])}). "
    "Отже, оцінка впливу курсу чутлива до окремих шокових місяців."
)

# 4. ФАКТ vs ПРОГНОЗ
st.header("4. Прогноз на 1 місяць уперед проти факту (тестовий період)")
fig = go.Figure()
fig.add_trace(go.Scatter(x=test["date"], y=test["cpi_mom"], name="Факт", mode="lines+markers"))
fig.add_trace(go.Scatter(x=test["date"], y=model.predict(test), name="Прогноз моделі",
                         mode="lines+markers"))
fig.update_layout(xaxis_title="Дата", yaxis_title="Інфляція за місяць, %")
show_chart(fig)
st.caption("Кожна точка використовує фактичну інфляцію попереднього місяця. "
           "Це не оцінка точності прогнозу на 6 місяців.")

# 5. ФІНАЛЬНА МОДЕЛЬ
st.header("5. Фінальна модель і точковий прогноз")
final_model = fit_final_model(df_feat)

c7, c8, c9 = st.columns(3)
c7.metric("Спостережень", len(df_feat))
c8.metric("R²", f"{final_model.rsquared:.3f}")
c9.metric("R² adj.", f"{final_model.rsquared_adj:.3f}")
coef_table(final_model)

st.subheader("Точковий прогноз на 6 місяців")
last = df_feat.iloc[-1]
future = pd.date_range(last["date"] + pd.DateOffset(months=1), periods=6, freq="MS")
cpi, u1, u2 = last["cpi_mom"], last["usd_change"], df_feat["usd_change"].iloc[-2]
forecasts = []
for date in future:
    X = pd.DataFrame({"cpi_l1": [cpi], "usd_l1": [u1], "usd_l2": [u2], "month": [date.month]})
    cpi = float(final_model.predict(X).iloc[0])
    forecasts.append(cpi)
    u2, u1 = u1, 0  # стабільний курс: нульова місячна зміна

forecast = pd.DataFrame({"date": future, "forecast_cpi_mom": forecasts})
show_chart(px.line(forecast, x="date", y="forecast_cpi_mom", markers=True, labels=LABELS,
                   title="Прогноз місячної інфляції за стабільного курсу, %"))
forecast_view = pd.DataFrame({
    "Місяць": [f"{MONTH_NAMES[d.month].capitalize()} {d.year}" for d in forecast["date"]],
    "Прогноз інфляції за місяць, %": forecast["forecast_cpi_mom"].round(2),
})
show_table(forecast_view, hide_index=True)
st.info("Точковий прогноз без довірчого інтервалу. Сценарії та квантилі є на сторінці симуляцій.")