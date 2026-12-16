# tests/test_data.py
# Запуск: pytest tests
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data  # noqa: E402
from tests.fake_raw import make_raw  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    make_raw(folder)
    prices = data.load_prices(folder / "wfp_food_prices_ukr.csv")
    usd = data.load_usd(cache=folder / "usd_nbu.csv", end="2025-10-31")
    cpi = data.load_cpi(folder / "cpi_food.csv")
    monthly = data.build_monthly(prices, usd, cpi)
    return prices, monthly


def test_schema(built):
    prices, monthly = built
    assert list(prices.columns) == data.PRICES_COLS
    assert list(monthly.columns) == data.MONTHLY_COLS


def test_filters_and_unique_rows(built):
    prices, _ = built
    assert (prices.price > 0).all()
    assert not prices.duplicated(data.KEYS + ["date"]).any()
    assert (prices.date.dt.day == 1).all()


def test_pct_change_only_between_adjacent_months(built):
    prices, _ = built
    p = prices.sort_values(data.KEYS + ["date"]).reset_index(drop=True)
    g = p.groupby(data.KEYS, dropna=False)
    gap = (p.date - g.date.shift()).dt.days
    # Там, де розрив між місяцями більший за 31 день, зміни ціни не має бути
    assert p.loc[gap > 31, "pct_change"].isna().all()
    ok = gap.between(28, 31)
    expected = (p.price / g.price.shift() - 1) * 100
    assert np.allclose(p.loc[ok, "pct_change"], expected[ok])


def test_monthly_values(built):
    _, monthly = built
    assert monthly.date.min() == pd.Timestamp("2015-01-01")
    assert monthly.date.is_monotonic_increasing
    assert monthly.cpi_mom.between(-10, 10).all()
    assert monthly.usd_change.notna().all()


def test_outlier_log_keeps_data(built):
    prices, _ = built
    out = data.flag_outliers(prices)
    assert len(out) >= 1
    assert (out.decision == "залишено").all()
    # Журнал нічого не видаляє з таблиці цін
    assert len(prices) > len(out)


def test_non_food_and_aggregate_removed(built):
    prices, _ = built
    assert "Fuel (diesel)" not in set(prices["product"])
    assert prices["region"].notna().all()


def test_hxl_row_is_skipped_only_when_present(tmp_path):
    make_raw(tmp_path)
    a = data.load_prices(tmp_path / "wfp_food_prices_ukr.csv")
    b = data.load_prices(tmp_path / "wfp_with_hxl.csv")
    assert len(a) == len(b)


def test_usd_rate_is_per_one_unit(monkeypatch, tmp_path):
    # відповідь НБУ за 2015 рік: курс подано за 100 одиниць
    payload = [
        {"exchangedate": "05.01.2015", "rate": 1576.8556, "units": 100, "rate_per_unit": 15.768556},
        {"exchangedate": "06.01.2015", "rate": 1577.9566, "units": 100, "rate_per_unit": 15.779566},
        {"exchangedate": "05.02.2015", "rate": 29.5, "units": 1, "rate_per_unit": 29.5},
    ]

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    monkeypatch.setattr(data.requests, "get", lambda *a, **k: Resp())
    usd = data.load_usd(start="2015-01-01", end="2015-02-28", cache=tmp_path / "usd.csv")
    assert usd.loc["2015-01-01"] == pytest.approx(15.774, abs=0.01)
    assert usd.loc["2015-02-01"] == pytest.approx(29.5)


def test_stale_usd_cache_is_rejected(tmp_path):
    # старий файл курсу за 100 одиниць має зупиняти запуск
    pd.DataFrame({"date": ["2015-01-05", "2015-01-06"], "rate": [1576.8, 1577.9]}).to_csv(
        tmp_path / "usd.csv", index=False)
    with pytest.raises(SystemExit):
        data.load_usd(start="2015-01-01", end="2015-02-28", cache=tmp_path / "usd.csv")


def test_steady_inflation_is_not_flagged_as_outlier():
    # ряд зі сталим зростанням 4% на місяць не має потрапляти в журнал викидів за рівнем
    dates = pd.date_range("2015-01-01", periods=96, freq="MS")
    price = 10 * 1.04 ** np.arange(96)
    df = pd.DataFrame({"date": dates, "region": "Kyiv", "market": "Kyiv", "category": "c",
                       "product": "Milk", "unit": "L", "price": price})
    df["pct_change"] = df.price.pct_change() * 100
    assert len(data.flag_outliers(df)) == 0
