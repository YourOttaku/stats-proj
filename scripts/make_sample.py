# непотріб фактично, треба лише для прогонки скриптів, числа штучні(очевидно)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import MONTHLY_COLS, PRICES_COLS, SAMPLE  # noqa: E402

SERIES = [
    ("Київська", "Київ", "cereals and tubers", "Wheat flour", "KG", 22.0),
    ("Харківська", "Харків", "milk and dairy", "Milk", "L", 28.0),
    ("Львівська", "Львів", "meat, fish and eggs", "Eggs", "10", 45.0),
    ("Київська", "Київ", "oil and fats", "Oil (sunflower)", "L", 48.0),
    ("Харківська", "Харків", "vegetables and fruits", "Cabbage", "KG", 11.0),
]


def make_prices(rng):
    months = pd.date_range("2024-01-01", periods=10, freq="MS")
    rows = []
    for region, market, cat, prod, unit, base in SERIES:
        price, prev = base, None
        for d in months:
            price *= 1 + rng.normal(0.8, 2.0) / 100
            change = np.nan if prev is None else (price / prev - 1) * 100
            rows.append((d, region, market, cat, prod,
                        unit, round(price, 2), change))
            prev = price
    return pd.DataFrame(rows, columns=PRICES_COLS)


def make_monthly(rng):
    months = pd.date_range("2021-01-01", periods=50, freq="MS")
    usd = 27.5 * np.exp(np.cumsum(rng.normal(0.004, 0.012, 50)))
    usd_change = np.r_[np.nan, np.diff(usd) / usd[:-1] * 100]
    cpi = 0.6 + 0.25 * \
        np.nan_to_num(np.r_[np.nan, usd_change[:-1]]) + rng.normal(0, 0.7, 50)
    basket = cpi + rng.normal(0, 0.5, 50)
    return pd.DataFrame({"date": months, "cpi_mom": cpi.round(1), "usd": usd.round(4),
                         "usd_change": usd_change.round(4),
                         "basket_change": basket.round(4)})[MONTHLY_COLS]


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    SAMPLE.mkdir(parents=True, exist_ok=True)
    make_prices(rng).to_csv(SAMPLE / "prices.csv", index=False)
    make_monthly(rng).to_csv(SAMPLE / "monthly.csv", index=False)
    print("зразок збережено в data/sample")
