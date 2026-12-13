# src/models.py
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

FORMULA = "cpi_mom ~ cpi_l1 + usd_l1 + usd_l2 + C(month)"

def make_features(m: pd.DataFrame) -> pd.DataFrame:
    """Створює лагові ознаки. Використовуємо тільки минулу інформацію."""
    d = m.sort_values("date").copy()
    d["cpi_l1"] = d["cpi_mom"].shift(1)
    d["usd_l1"] = d["usd_change"].shift(1)
    d["usd_l2"] = d["usd_change"].shift(2)
    d["month"] = d["date"].dt.month
    return d.dropna(subset=["cpi_mom", "cpi_l1", "usd_l1", "usd_l2"]).reset_index(drop=True)

def evaluate(d: pd.DataFrame, horizon: int = 12):
    """
    Навчання на всіх даних крім останніх `horizon` місяців.
    Повертає модель, MAE моделі та MAE наївного прогнозу.
    """
    train = d.iloc[:-horizon]
    test = d.iloc[-horizon:]

    model = smf.ols(FORMULA, data=train).fit()

    pred = model.predict(test)
    mae_model = np.mean(np.abs(test["cpi_mom"] - pred))
    mae_naive = np.mean(np.abs(test["cpi_mom"] - test["cpi_l1"]))  # "як минулого місяця"

    return model, mae_model, mae_naive, train, test

def diagnostics(model):
    """Базова діагностика моделі."""
    dw = durbin_watson(model.resid)
    
    # Breusch-Pagan
    bp_test = het_breuschpagan(model.resid, model.model.exog)
    
    # VIF
    exog = model.model.exog
    vif = [variance_inflation_factor(exog, i) for i in range(exog.shape[1])]
    
    return {
        "r2": model.rsquared,
        "r2_adj": model.rsquared_adj,
        "dw": dw,
        "bp_pvalue": bp_test[1],
        "vif": vif,
        "params": model.params,
        "pvalues": model.pvalues
    }