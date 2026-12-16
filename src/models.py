# src/models.py
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

FORMULA = "cpi_mom ~ cpi_l1 + usd_l1 + usd_l2 + C(month)"
PEAKS = " + shock_2015_03 + shock_2022_03"
YEARS = " + era_2015 + era_2022"


def make_features(m: pd.DataFrame) -> pd.DataFrame:
    """Створює лагові ознаки. Використовуємо тільки минулу інформацію."""
    d = m.sort_values("date").copy()
    d["date"] = pd.to_datetime(d["date"])
    d["cpi_l1"] = d["cpi_mom"].shift(1)
    d["usd_l1"] = d["usd_change"].shift(1)
    d["usd_l2"] = d["usd_change"].shift(2)
    d["month"] = d["date"].dt.month
    return d.dropna(subset=["cpi_mom", "cpi_l1", "usd_l1", "usd_l2"]).reset_index(drop=True)


def evaluate(d: pd.DataFrame, horizon: int = 12):
    """Навчання без останніх `horizon` місяців: модель, MAE моделі та наївного, train, test."""
    train = d.iloc[:-horizon].copy()
    test = d.iloc[-horizon:].copy()
    model = smf.ols(FORMULA, data=train).fit()
    mae_model = float(np.mean(np.abs(test["cpi_mom"] - model.predict(test))))
    mae_naive = float(np.mean(np.abs(test["cpi_mom"] - test["cpi_l1"])))
    return model, mae_model, mae_naive, train, test


def seasonal_comparison(d: pd.DataFrame, horizon: int = 12):
    """
    Прогнози на 1 місяць уперед із перенавчанням щомісяця:
    MAE моделі та MAE середнього цього ж календарного місяця за минулі роки.
    """
    err_model, err_season = [], []
    for i in range(len(d) - horizon, len(d)):
        past, now = d.iloc[:i], d.iloc[[i]]
        fact = now["cpi_mom"].iloc[0]
        pred = smf.ols(FORMULA, data=past).fit().predict(now).iloc[0]
        season = past.loc[past["month"] == now["month"].iloc[0], "cpi_mom"].mean()
        err_model.append(abs(fact - pred))
        err_season.append(abs(fact - season))
    return float(np.mean(err_model)), float(np.mean(err_season))


def fit_final_model(d: pd.DataFrame):
    """Фінальна модель, навчена на ВСІХ доступних даних (для симуляцій)."""
    return smf.ols(FORMULA, data=d).fit()


def diagnostics(model):
    """Діагностика моделі (VIF без Intercept)."""
    exog = model.model.exog
    vif = {
        name: float(variance_inflation_factor(exog, i))
        for i, name in enumerate(model.model.exog_names)
        if name.lower() != "intercept"
    }
    return {
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "dw": float(durbin_watson(model.resid)),
        "bp_pvalue": float(het_breuschpagan(model.resid, exog)[1]),
        "vif": vif,
        "params": model.params,
        "pvalues": model.pvalues,
        "resid": model.resid,
    }


def structural_breaks_check(d: pd.DataFrame, horizon: int = 12):
    """Перевіряє злами 2015 і 2022 років. Повертає таблицю та модель із даммі на піки."""
    df_sb = d.copy()
    period = df_sb["date"].dt.to_period("M")
    df_sb["shock_2015_03"] = (period == pd.Period("2015-03", freq="M")).astype(int)
    df_sb["shock_2022_03"] = (period == pd.Period("2022-03", freq="M")).astype(int)
    df_sb["era_2015"] = (df_sb["date"].dt.year == 2015).astype(int)
    df_sb["era_2022"] = (df_sb["date"].dt.year == 2022).astype(int)

    def row(name, model, n, mae=None, naive=None):
        return {
            "Варіант": name,
            "N": int(n),
            "R²": round(float(model.rsquared), 3),
            "R² adj.": round(float(model.rsquared_adj), 3),
            "usd_l1": round(float(model.params["usd_l1"]), 3),
            "p (usd_l1)": round(float(model.pvalues["usd_l1"]), 4),
            "MAE тесту": None if mae is None else round(mae, 3),
            "MAE наївного": None if naive is None else round(naive, 3),
        }

    base = smf.ols(FORMULA, data=df_sb).fit()
    peaks = smf.ols(FORMULA + PEAKS, data=df_sb).fit()
    years = smf.ols(FORMULA + YEARS, data=df_sb).fit()
    rows = [
        row("Усі дані (базова формула)", base, len(df_sb)),
        row("+ Даммі березень 2015 та березень 2022", peaks, len(df_sb)),
        row("+ Даммі роки 2015 та 2022", years, len(df_sb)),
    ]

    no_2015 = d[d["date"].dt.year != 2015].reset_index(drop=True)
    if len(no_2015) > horizon + 15:
        m, mae, naive, _, _ = evaluate(no_2015, horizon)
        rows.append(row("Без 2015 року", m, len(no_2015), mae, naive))

    only_2023 = d[d["date"].dt.year >= 2023].reset_index(drop=True)
    h = min(horizon, max(3, len(only_2023) // 4))
    if len(only_2023) > h + 8:
        m, mae, naive, _, _ = evaluate(only_2023, h)
        rows.append(row(f"Лише 2023+ (тест {h} міс.)", m, len(only_2023), mae, naive))

    return pd.DataFrame(rows), peaks