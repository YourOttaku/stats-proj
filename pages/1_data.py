# фільтри за товаром і областю, якість даних, журнал викидів.
import plotly.express as px
import streamlit as st

from src.data import load_outliers, load_processed, quality_report
from src.names import CATEGORY, MARKET, PRODUCT, REGION, UNIT

st.set_page_config(page_title="Дані", layout="wide")


@st.cache_data
def get_data():
    return load_processed()


#  колонки, у файлах назви колонок не змінюються
LABELS = {
    "date": "Дата", "region": "Область", "market": "Ринок", "category": "Категорія",
    "product": "Товар", "unit": "Одиниця", "price": "Ціна, грн",
    "pct_change": "Зміна ціни, %", "ratio": "Відношення до локальної медіани",
    "share": "Частка позначених рядів товару",
    "reason": "Причина позначки", "suggestion": "Попередня оцінка",
    "decision": "Рішення", "comment": "Коментар",
}
# переклад колонок
COLUMN_MAPS = {"region": REGION, "market": MARKET, "category": CATEGORY,
               "product": PRODUCT, "unit": UNIT}


def show(df):
    # таблиця з тире замість None у порожніх клітинках
    st.dataframe(df.style.format(precision=2, na_rep="—"), hide_index=True)


def pretty(df):
    # лише для показу: дата без часу, числа з двома знаками, порожні коментарі без None
    out = df.copy()
    for col, mapping in COLUMN_MAPS.items():
        if col in out:
            out[col] = out[col].map(mapping).fillna(out[col])
    for c in out.columns:
        if str(out[c].dtype).startswith("datetime"):
            out[c] = out[c].dt.strftime("%Y-%m")
    out = out.round(2)
    if "comment" in out:
        out["comment"] = out["comment"].fillna("")
    return out


prices, monthly, is_sample = get_data()

st.title("Дані")
if is_sample:
    st.warning("Показано синтетичний тестовий зразок, а не реальні дані")

tab_prices, tab_quality, tab_outliers = st.tabs(
    ["Ціни", "Якість даних", "Викиди та рішення"]
)

with tab_prices:
    c1, c2, c3 = st.columns([2, 1, 3])
    product = c1.selectbox("Товар", sorted(prices["product"].unique(), key=lambda x: PRODUCT.get(x, x)),
                           format_func=lambda x: PRODUCT.get(x, x))
    sub = prices[prices["product"] == product]
    # одиниці виміру не змішуються:ціни показуються для однієї
    units = sorted(sub["unit"].unique())
    unit = c2.selectbox("Одиниця виміру", units,
                        format_func=lambda x: UNIT.get(x, x))
    sub = sub[sub["unit"] == unit]
    regions = sorted(sub["region"].dropna().unique())
    chosen = c3.multiselect(
        "Області", regions, default=regions, format_func=lambda x: REGION.get(x, x))
    sub = sub[sub["region"].isin(chosen)]

    d_min, d_max = sub.date.min(), sub.date.max()
    if sub.empty:
        st.info("Для обраних фільтрів даних немає")
    else:
        if d_min < d_max:
            lo, hi = st.slider(
                "Період", min_value=d_min.to_pydatetime(), max_value=d_max.to_pydatetime(),
                value=(d_min.to_pydatetime(), d_max.to_pydatetime()), format="YYYY-MM",
            )
            sub = sub[(sub.date >= lo) & (sub.date <= hi)]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Спостережень", len(sub))
        m2.metric("Областей", sub["region"].nunique())
        m3.metric("Ринків", sub["market"].nunique())
        m4.metric("Остання дата", sub.date.max().strftime("%Y-%m"))

        by_region = st.checkbox("Окрема лінія для кожної області")
        if by_region:
            line = sub.groupby(["date", "region"], as_index=False)[
                "price"].median()
            line["region"] = line["region"].map(REGION).fillna(line["region"])
            fig = px.line(line, x="date", y="price", color="region",
                          labels={"date": "Дата", "price": "Ціна, грн", "region": "Область"})
        else:
            line = sub.groupby("date", as_index=False)["price"].median()
            fig = px.line(line, x="date", y="price",
                          labels={"date": "Дата", "price": "Медіанна ціна, грн"})
        fig.update_layout(
            title=f"{PRODUCT.get(product, product)}, грн за {UNIT.get(unit, unit)}")
        st.plotly_chart(fig)

        hist_data = sub.dropna(subset=["pct_change"])
        if not hist_data.empty:
            fig2 = px.histogram(hist_data, x="pct_change", nbins=40,
                                labels={"pct_change": "Місячна зміна ціни, %"})
            fig2.update_layout(
                title="Розподіл місячних змін цін", yaxis_title="Кількість")
            st.plotly_chart(fig2)

        shown = pretty(sub).rename(columns=LABELS).sort_values(
            ["Дата", "Область"], ascending=[False, True])
        st.dataframe(shown, hide_index=True)
        st.download_button("Завантажити вибірку у форматі CSV",
                           sub.to_csv(index=False).encode("utf-8"),
                           file_name="prices_selection.csv", mime="text/csv")

with tab_quality:
    st.subheader("Показники якості очищених даних")
    st.dataframe(quality_report(prices, monthly), hide_index=True)
    st.subheader("Місячна таблиця: індекс цін, курс долара, зміна кошика")
    st.dataframe(
        pretty(monthly).rename(columns={
            "date": "Дата", "cpi_mom": "Інфляція за місяць, %", "usd": "Курс долара, грн",
            "usd_change": "Зміна курсу, %", "basket_change": "Зміна кошика, %",
        }).sort_values("Дата", ascending=False),
        hide_index=True,
    )

with tab_outliers:
    st.write(
        "Підозрілі значення не видаляються автоматично. Кожен випадок має рішення "
        "(залишити чи виправити) та пояснення: частина стрибків є реальними ціновими "
        "шоками, зокрема навесні 2022 року"
    )
    outliers = load_outliers()
    if outliers is None:
        st.info("Журнал викидів з'явиться після виконання python -m src.data")
    else:
        st.metric("Позначених значень", len(outliers))
        st.dataframe(pretty(outliers).rename(columns=LABELS), hide_index=True)
