# запуск python -m src.data
import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SAMPLE = ROOT / "data" / "sample"

WFP_FILE = RAW / "wfp_food_prices_ukr.csv"
CPI_FILE = RAW / "cpi_food.csv"
USD_FILE = RAW / "usd_nbu.csv"

# з січня 2015 до минулого місяця
START = "2015-01-01"

# ряд цін = одна комбінація цих колонок, pct_change рахується лише всередині ряду
KEYS = ["region", "market", "category", "product", "unit"]

# очищення таблиць
PRICES_COLS = ["date", "region", "market", "category", "product", "unit",
               "price", "pct_change"]
MONTHLY_COLS = ["date", "cpi_mom", "usd", "usd_change", "basket_change"]

# позначення підозрілих значень (значення зберігаються)
JUMP_LIMIT = 50.0   # місячна зміна ціни більше ніж на 50% за модулем
LEVEL_RATIO = 3.0   # ціна відрізняється від медіани свого ряду більш ніж у 3 рази
SHOCK_START, SHOCK_END = "2022-02-01", "2022-06-01"

# WFP має не лише їжу та агреговані ряди avg
MASS_SHARE = 0.3    # частка рядів товару в місяці, з якої стрибок вважається масовим
NON_FOOD = "non-food"
AGGREGATE_MARKET = "National Average"


# WFP

def _has_hxl_row(path):
    # другий рядок файлу WFP містить HXL
    with open(path, encoding="utf-8-sig") as f:
        f.readline()
        second = f.readline()
    return second.lstrip().startswith("#")


def load_prices(path=WFP_FILE, start=START):
    path = Path(path)
    skip = [1] if _has_hxl_row(path) else None
    df = pd.read_csv(path, skiprows=skip, parse_dates=["date"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # лише роздрібні ціни в гривнях
    df = df[(df.pricetype == "Retail") & (
        df.currency == "UAH") & (df.price > 0)]
    # лише продукти харчування та лише реальні ринки
    df = df[(df.category != NON_FOOD) & (df.market != AGGREGATE_MARKET)]
    df = df.rename(columns={"admin1": "region", "commodity": "product"})
    df = df[df.date >= pd.Timestamp(start)].copy()

    # усереднення ряд/місяць(можливі повтори)
    df["date"] = df.date.dt.to_period("M").dt.to_timestamp()
    df = df.groupby(KEYS + ["date"], as_index=False, dropna=False).price.mean()

    # зміна лише між сусідніми місяцями ряду
    g = df.groupby(KEYS, dropna=False)
    gap = (df.date - g.date.shift()).dt.days
    df["pct_change"] = (df.price / g.price.shift() - 1) * 100
    df.loc[~gap.between(28, 31), "pct_change"] = float("nan")
    return df[PRICES_COLS]


# курс НБУ

def _fetch_usd(start, end):
    url = ("https://bank.gov.ua/NBU_Exchange/exchange_site"
           f"?start={start}&end={end}&valcode=usd&sort=exchangedate&order=asc&json")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    df["date"] = pd.to_datetime(df.exchangedate, format="%d.%m.%Y")
    # у частині записів НБУ курс подано за 100 од., береться 1 од.
    if "rate_per_unit" in df:
        df["rate"] = pd.to_numeric(df["rate_per_unit"])
    else:
        df["rate"] = pd.to_numeric(df["rate"]) / \
            pd.to_numeric(df.get("units", 1))
    return df[["date", "rate"]]


def load_usd(start=START, end=None, cache=USD_FILE, refresh=False):
    first = (pd.Timestamp(start) - pd.DateOffset(months=1)).strftime("%Y%m%d")
    last = pd.Timestamp(end or date.today()).strftime("%Y%m%d")
    cache = Path(cache)
    if cache.exists() and not refresh:
        daily = pd.read_csv(cache, parse_dates=["date"])
    else:
        daily = _fetch_usd(first, last)
        cache.parent.mkdir(parents=True, exist_ok=True)
        daily.to_csv(cache, index=False)
    # запобіжник: курс долара не може бути понад 200 (інакше це курс за 100 одиниць)
    if daily.rate.max() > 200:
        sys.exit("У файлі курсу є значення понад 200, скорш за все курс за 100 одиниць "
                 "Видали data/raw/usd_nbu.csv та запусти python -m src.data знову(серега так, це я тобі)")
    return daily.set_index("date").rate.resample("MS").mean().rename("usd")


# держстат

def load_cpi(path=CPI_FILE):
    # csv: колонки date, index; індекс до попереднього місяця
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(
        df["date"].str.strip(), format="mixed", dayfirst=True)
    df["date"] = df.date.dt.to_period("M").dt.to_timestamp()
    idx = pd.to_numeric(df["index"].str.replace(
        ",", ".").str.strip(), errors="coerce")
    cpi = (idx - 100).rename("cpi_mom")
    cpi.index = df["date"]
    cpi = cpi.dropna().sort_index()
    cpi = cpi[~cpi.index.duplicated(keep="last")]
    if ((idx < 90) | (idx > 130)).any():
        print("ALERT: у файлі індексу є значення поза межами 90-130, неправильний формат")
    return cpi


#  місячна таблиця

def build_monthly(prices, usd, cpi, start=START):
    # від start до останнього місяця для якого є індекс
    idx = pd.date_range(start, cpi.index.max(), freq="MS", name="date")
    m = pd.DataFrame(index=idx).join(cpi).join(usd)
    m["usd_change"] = m.usd.pct_change(fill_method=None) * 100
    # для першого місяця зміну курсу береться відносно місяця перед початком
    prev = usd[usd.index < pd.Timestamp(start)]
    if len(prev) and pd.notna(m.usd.iloc[0]):
        m.loc[m.index[0], "usd_change"] = (
            m.usd.iloc[0] / prev.iloc[-1] - 1) * 100
    basket = prices.groupby(
        "date")["pct_change"].median().rename("basket_change")
    m = m.join(basket)
    return m.reset_index()[MONTHLY_COLS]


#  викиди та якість

def flag_outliers(prices, jump=JUMP_LIMIT, ratio=LEVEL_RATIO):
    # сам по собі нічо не видаляє
    d = prices.sort_values(KEYS + ["date"]).copy()
    # порівняння з локальною медіаною, а не з медіаною всього ряду: інакше через інфляцію 2015-2026 років ціни перших і останніх років були б у outliers
    med = d.groupby(KEYS, dropna=False).price.transform(
        lambda s: s.rolling(13, center=True, min_periods=5).median())
    d["ratio"] = d.price / med
    by_jump = d["pct_change"].abs() > jump
    by_level = (d.ratio > ratio) | (d.ratio < 1 / ratio)
    out = d[by_jump | by_level].copy()
    out["reason"] = np.select(
        [(by_jump & by_level)[out.index].to_numpy(), by_jump[out.index].to_numpy()],
        ["стрибок і відхилення від медіани", "стрибок за місяць"],
        default="відхилення від медіани ряду")
    # позначення рядів того самого товару в цьому місяці якщо стрибок масовий
    grp = ["product", "unit", "date"]
    total = prices.groupby(grp).size().rename("total")
    flagged = out.groupby(grp).size().rename("flagged")
    share = (flagged / total).rename("share")
    out = out.join(share, on=grp)
    in_shock = out.date.between(SHOCK_START, SHOCK_END)
    out["suggestion"] = np.select(
        [in_shock, out["share"] >= MASS_SHARE],
        ["Реальний шок весни 2022 року",
         "Масове явище через зміну сезону та/або вторгнення росії в Україну в лютому 2022"],
        default="ізольований випадок: перевірити вручну")
    out["decision"] = "залишено"
    out["comment"] = ""
    cols = ["date", "region", "market", "category", "product", "unit", "price",
            "pct_change", "ratio", "share", "reason", "suggestion", "decision", "comment"]
    return out[cols].sort_values(["date", "product"]).reset_index(drop=True)


def quality_report(prices, monthly):
    # таблиця показників якості заповнюється на сторінці даних і в консолі
    series = prices.groupby(KEYS, dropna=False).ngroups
    months = pd.date_range(prices.date.min(), prices.date.max(), freq="MS")
    missing_months = months.difference(pd.DatetimeIndex(prices.date.unique()))
    rows = [
        ("Рядків у таблиці цін", f"{len(prices):,}".replace(",", " ")),
        ("Значень зміни ціни",
         f"{prices['pct_change'].notna().sum():,}".replace(",", " ")),
        ("Рядів", series),
        ("Товарів", prices["product"].nunique()),
        ("Областей", prices["region"].nunique()),
        ("Ринків", prices["market"].nunique()),
        ("Перша дата цін", prices.date.min().strftime("%Y-%m")),
        ("Остання дата цін", prices.date.max().strftime("%Y-%m")),
        ("Місяців без жодної ціни WFP", len(missing_months)),
        ("Перший місяць місячної таблиці", monthly.date.min().strftime("%Y-%m")),
        ("Останній місяць місячної таблиці", monthly.date.max().strftime("%Y-%m")),
        ("Пропусків індексу цін", int(monthly.cpi_mom.isna().sum())),
        ("Пропусків курсу долара", int(monthly.usd.isna().sum())),
        ("Місяців без зміни кошика", int(monthly.basket_change.isna().sum())),
    ]
    return pd.DataFrame(rows, columns=["Показник", "Значення"]).astype({"Значення": str})


# збереження та читання

def save_processed(prices, monthly, outliers, folder=PROCESSED):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    prices.to_csv(folder / "prices.csv", index=False)
    monthly.to_csv(folder / "monthly.csv", index=False)
    outliers.to_csv(folder / "outliers.csv", index=False)


def load_processed():
    # якщо чистих файлів нема беруться тестові
    for folder, is_sample in ((PROCESSED, False), (SAMPLE, True)):
        p, m = folder / "prices.csv", folder / "monthly.csv"
        if p.exists() and m.exists():
            prices = pd.read_csv(p, parse_dates=["date"])
            monthly = pd.read_csv(m, parse_dates=["date"])
            return prices, monthly, is_sample
    raise FileNotFoundError(
        "CRITICAL ERROR: can't find processed data nor sample data")


def load_outliers():
    path = PROCESSED / "outliers.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return None


#  повний конвеєр

def build_all(refresh_usd=False):
    for f in (WFP_FILE, CPI_FILE):
        if not f.exists():
            sys.exit(
                f"File not found {f.relative_to(ROOT)}")
    prices = load_prices()
    usd = load_usd(refresh=refresh_usd)
    cpi = load_cpi()
    monthly = build_monthly(prices, usd, cpi)
    outliers = flag_outliers(prices)
    save_processed(prices, monthly, outliers)

    print("Дані збережено в data/processed")
    print(quality_report(prices, monthly).to_string(index=False))
    print(f"Підозрілих значень у outliers(sus): {len(outliers)}")
    print("Треба дивитись журнал викидів, міняти слід decision та comment(навіть якщо буде deleted воно не видалиться, сорі це зайва праця :D)")
    return prices, monthly, outliers


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Побудова очищених таблиць цін і місячних показників")
    ap.add_argument("--refresh-usd", action="store_true",
                    help="заново завантажити курс долара з API НБУ")
    build_all(ap.parse_args().refresh_usd)
