# src/simulate.py
import numpy as np
import pandas as pd

def simulate(model, history, usd_path, n=10_000, seed=42):
    rng = np.random.default_rng(seed)
    resid = model.resid.to_numpy()
    last = history.iloc[-1]
    cpi = np.full(n, last.cpi_mom)
    u1, u2 = last.usd_change, history.usd_change.iloc[-2]
    dates = pd.date_range(last.date + pd.DateOffset(months=1),
                          periods=len(usd_path), freq="MS")
    paths = []
    for date, u in zip(dates, usd_path):
        X = pd.DataFrame({"cpi_l1": cpi, "usd_l1": u1,
                          "usd_l2": u2, "month": date.month})
        cpi = model.predict(X).to_numpy() + rng.choice(resid, n)
        paths.append(cpi)
        u2, u1 = u1, u
    return np.column_stack(paths)

def cumulative(paths):
    return (np.prod(1 + paths / 100, axis=1) - 1) * 100