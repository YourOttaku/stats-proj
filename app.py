# app.py
# запуск streamlit run app.py
import streamlit as st

from src.data import load_processed

st.set_page_config(page_title="Інфляція продовольства", layout="wide")

st.title("Ціни на продукти та прогноз інфляції")
st.write(
    "Застосунок описує, як змінювалися роздрібні ціни на продукти харчування в Україні, "
    "порівнює категорії та області, прогнозує місячну продовольчу інфляцію на 3-6 місяців "
    "і симулює сценарії зміни курсу долара. Оберіть розділ у меню зліва."
)

prices, monthly, is_sample = load_processed()

if is_sample:
    st.warning(
        "Якщо ви це бачите значить файли не завантажені/відсутні, це лише тестові зразки для прогону. "
        "Щоб побачити реальні дані, слід виконати python -m src.data"
    )

c1, c2, c3, c4 = st.columns(4)
c1.metric("Рядків у таблиці цін", f"{len(prices):,}".replace(",", " "))
c2.metric("Товарів", prices["product"].nunique())
c3.metric("Областей", prices["region"].nunique())
c4.metric("Остання дата цін", prices.date.max().strftime("%Y-%m"))

st.subheader("Розділи")
st.markdown(
    """
- **Дані:** джерела, фільтри за товаром і областю, якість даних, журнал викидів
- **Статистика:** описові характеристики, довірчі інтервали, закон розподілу
- **Моделі:** динаміка цін, регресія та прогноз інфляції
- **Сценарії:** ANOVA, симуляції Монте-Карло, висновки
"""
)

st.subheader("Джерела даних")
st.markdown(
    """
- [WFP Food Prices (HDX): роздрібні ціни за ринками та областями](https://data.humdata.org/dataset/wfp-food-prices-for-ukraine)
- [Держстат: індекси споживчих цін на продукти харчування](https://stat.gov.ua/uk/search?f%5B0%5D=content_type%3Apress_release%3Aexpress_release&query=Індекси%20споживчих%20цін%20на%20товари%20та%20послуги&page=1)
- [Держстат: зміни цін (тарифів) на споживчі товари (послуги)](https://stat.gov.ua/uk/datasets/zminy-tsin-taryfiv-na-spozhyvchi-tovary-posluhy)
- [API НБУ: офіційний курс долара США до гривні](https://bank.gov.ua/NBU_Exchange/exchange_site?start=20141201&end=20261215&valcode=usd&sort=exchangedate&order=asc&json)
"""
)
