# генерація фейкових даних для прогонки
import numpy as np
import pandas as pd

PRODUCTS = [
    ("cereals and tubers", "Wheat flour", "KG", 18.0),
    ("cereals and tubers", "Potatoes", "KG", 9.0),
    ("milk and dairy", "Milk", "L", 20.0),
    ("meat, fish and eggs", "Eggs", "10", 25.0),
    ("oil and fats", "Oil (sunflower)", "L", 30.0),
    ("vegetables and fruits", "Cabbage", "KG", 6.0),
]
MARKETS = [("Kyiv", "Kyiv"), ("Kharkivska", "Kharkiv"), ("Lvivska", "Lviv")]


def make_raw(folder, seed=0, end="2025-10-01"):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2014-10-01", end, freq="MS")
    rows = []
    for cat, prod, unit, base in PRODUCTS:
        for region, market in MARKETS:
            price = base
            for d in months:
                step = rng.normal(0.8, 2.0)
                if pd.Timestamp("2022-03-01") <= d <= pd.Timestamp("2022-04-01"):
                    step += 12
                price *= 1 + step / 100
                # пропуски в рядах для перевірки логіки 28-31 днів
                if rng.random() < 0.05:
                    continue
                rows.append((d + pd.Timedelta(days=int(rng.integers(0, 20))), region,
                             market, cat, prod, unit, "actual", "Retail", "UAH", price))
    df = pd.DataFrame(rows, columns=["date", "admin1", "market", "category", "commodity",
                                     "unit", "priceflag", "pricetype", "currency", "price"])
    # технічна помилка: ціна помилково помножена на 10
    df.loc[df.index[500], "price"] *= 10
    # дубль у тому самому місяці та рядку
    df = pd.concat([df, df.iloc[[100]].assign(
        price=df.iloc[100].price * 1.02)])
    # те що має фільтруватись
    junk = df.iloc[[0, 1, 2]].copy()
    junk["pricetype"] = ["Wholesale", "Retail", "Retail"]
    junk["currency"] = ["UAH", "USD", "UAH"]
    junk["price"] = [10.0, 1.0, 0.0]
    df = pd.concat([df, junk])
    extra = df.iloc[[10, 11]].copy()
    extra["category"] = ["non-food", "cereals and tubers"]
    extra["commodity"] = ["Fuel (diesel)", "Wheat flour"]
    extra["market"] = ["Kyiv", "National Average"]
    extra["admin1"] = ["Kyiv", np.nan]
    df = pd.concat([df, extra])
    df["date"] = df.date.dt.strftime("%Y-%m-%d")
    df.to_csv(folder / "wfp_food_prices_ukr.csv", index=False)
    # теж саме тільки для hxl
    hxl = {c: "#" + c for c in df.columns}
    pd.concat([pd.DataFrame([hxl]), df], ignore_index=True).to_csv(
        folder / "wfp_with_hxl.csv", index=False)

    cpi_months = pd.date_range("2015-01-01", end, freq="MS")
    cpi = pd.DataFrame({"date": cpi_months.strftime("%Y-%m"),
                        "index": (100 + rng.normal(0.8, 1.2, len(cpi_months))).round(1)})
    cpi["index"] = cpi["index"].astype(str).str.replace(".", ",", regex=False)
    cpi.to_csv(folder / "cpi_food.csv", index=False)

    days = pd.date_range("2014-12-01", end, freq="D")
    rate = 15 * np.exp(np.cumsum(rng.normal(0.0004, 0.004, len(days))))
    pd.DataFrame({"date": days, "rate": rate}).to_csv(
        folder / "usd_nbu.csv", index=False)
