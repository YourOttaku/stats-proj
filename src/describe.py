"""Описова статистика, довірчі інтервали та підбір закону розподілу.

Працює з відсотковими змінами цін, а не з абсолютними цінами: ціни мають тренд і різні одиниці
виміру, тому їхнє спільне середнє не має змісту.

Основні функції:
    describe(x) - характеристики однієї вибірки + довірчі інтервали
    describe_table(df) - таблиця для всього масиву та кожної категорії
    fit_distributions(x) - нормальний, Стьюдента, Лапласа: AIC, BIC, КС
    plot_hist_fits / plot_qq - гістограма з кривими щільності та QQ-графіки
    export_results() - зберігає таблиці й графіки для звіту
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

DISTRIBUTIONS = ("norm", "t", "laplace")
DIST_LABELS = {"norm": "Нормальний", "t": "Стьюдента", "laplace": "Лапласа"}
DIST_COLORS = {"norm": "#4da3ff", "t": "#ff6b6b", "laplace": "#5fd38d"}
BG, FG, GRID = "#0E1117", "#FAFAFA", "#555b66"  # кольори темної теми Streamlit

COLUMN_LABELS = {
    "group": "Група",
    "n": "n",
    "mean": "Середнє",
    "median": "Медіана",
    "var": "Дисперсія",
    "std": "Ст. відхилення",
    "skew": "Асиметрія",
    "kurt": "Ексцес",
    "mean_ci_lo": "Сер. ДІ (нижня)",
    "mean_ci_hi": "Сер. ДІ (верхня)",
    "var_ci_lo": "Дисп. ДІ (χ²) (нижня)",
    "var_ci_hi": "Дисп. ДІ (χ²) (верхня)",
    "var_boot_lo": "Дисп. ДІ (бутстреп) (нижня)",
    "var_boot_hi": "Дисп. ДІ (бутстреп) (верхня)",
    "skew_ci_lo": "Асим. ДІ (нижня)",
    "skew_ci_hi": "Асим. ДІ (верхня)",
}


#Допоміжне
def clean(x) -> np.ndarray:
    """Повертає масив float без NaN та нескінченностей."""
    arr = np.asarray(pd.Series(x, dtype="float64").dropna(), dtype=float)
    return arr[np.isfinite(arr)]


def _skew(a, axis=-1):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return stats.skew(a, axis=axis, bias=False)


def _var(a, axis=-1):
    return np.var(a, axis=axis, ddof=1)


def bootstrap_ci(x: np.ndarray, statistic, alpha=0.05, n_boot=2000, seed=42):
    #Перцентильний бутстреп-інтервал. Для константної вибірки повертає NaN
    if len(x) < 3 or np.ptp(x) == 0:
        return (np.nan, np.nan)
    batch = max(1, min(100, int(5_000_000 // len(x))))  # щоб не з'їсти пам'ять
    res = stats.bootstrap(
        (x,), statistic, n_resamples=n_boot, confidence_level=1 - alpha,
        method="percentile", batch=batch, vectorized=True,
        random_state=np.random.default_rng(seed),
    )
    ci = res.confidence_interval
    return (float(ci.low), float(ci.high))


#Описова статистика та довірчі інтервали
def describe(x, alpha=0.05, n_boot=2000, seed=42) -> dict:
    """Характеристики вибірки та (1-alpha) довірчі інтервали:
    * середнє - інтервал Стьюдента;
    * дисперсія - інтервал через χ² та, для порівняння, бутстреп-інтервал;
    * асиметрія - бутстреп (перцентильний).
    Ексцес - надлишковий (для нормального розподілу = 0).
    """
    x = clean(x)
    n = len(x)
    keys = ["n", "mean", "median", "var", "std", "skew", "kurt",
            "mean_ci_lo", "mean_ci_hi", "var_ci_lo", "var_ci_hi",
            "var_boot_lo", "var_boot_hi", "skew_ci_lo", "skew_ci_hi"]
    out = dict.fromkeys(keys, np.nan)
    out["n"] = n
    if n < 4:
        return out

    mean, var = x.mean(), x.var(ddof=1)
    with warnings.catch_warnings():  # майже константні вибірки: втрата точності
        warnings.simplefilter("ignore", RuntimeWarning)
        kurt = float(stats.kurtosis(x, bias=False))
    out.update(mean=mean, median=float(np.median(x)), var=var, std=var ** 0.5,
               skew=float(_skew(x)), kurt=kurt)
    if var == 0:
        out["mean_ci_lo"] = out["mean_ci_hi"] = mean
        return out

    lo, hi = stats.t.interval(1 - alpha, n - 1, loc=mean, scale=stats.sem(x))
    out["mean_ci_lo"], out["mean_ci_hi"] = float(lo), float(hi)

    chi = stats.chi2(n - 1)
    out["var_ci_lo"] = (n - 1) * var / chi.ppf(1 - alpha / 2)
    out["var_ci_hi"] = (n - 1) * var / chi.ppf(alpha / 2)

    out["var_boot_lo"], out["var_boot_hi"] = bootstrap_ci(x, _var, alpha, n_boot, seed)
    out["skew_ci_lo"], out["skew_ci_hi"] = bootstrap_ci(x, _skew, alpha, n_boot, seed)
    return out


def describe_table(df: pd.DataFrame, value="pct_change", by="category",
                   alpha=0.05, n_boot=2000, seed=42) -> pd.DataFrame:
    #Рядок «Усі» + по рядку на кожну категорію
    rows = [{"group": "Усі", **describe(df[value], alpha, n_boot, seed)}]
    for name, g in df.groupby(by, dropna=True):
        rows.append({"group": str(name), **describe(g[value], alpha, n_boot, seed)})
    return pd.DataFrame(rows)


def monthly_aggregate(df: pd.DataFrame, value="pct_change", date="date") -> pd.Series:
    #Медіана pct_change за місяць: один ряд замість тисяч залежних спостережень
    return df.dropna(subset=[value]).groupby(date)[value].median()


# Підбір закону розподілу
def fit_distributions(x) -> dict:
    #Підганяє норм./Стьюдента/Лапласа методом максимальної правдоподібності
    x = clean(x)
    n = len(x)
    rows, params = [], {}
    for name in DISTRIBUTIONS:
        dist = getattr(stats, name)
        try:
            p = dist.fit(x)
            ll = float(dist.logpdf(x, *p).sum())
            if not np.isfinite(ll):
                raise ValueError("loglik is not finite")
        except (RuntimeError, ValueError, FloatingPointError):
            continue
        #збій оптимізації MLE - пропускаємо цей закон
        #Передаємо CDF як функцію: kstest(x, "norm", args=...) у нових
        #версіях scipy падає з TypeError.
        ks = stats.kstest(x, dist(*p).cdf)
        k = len(p)
        params[name] = tuple(float(v) for v in p)
        rows.append({
            "dist": name, "Закон": DIST_LABELS[name], "k": k,
            "loglik": ll, "AIC": 2 * k - 2 * ll, "BIC": k * np.log(n) - 2 * ll,
            "KS D": float(ks.statistic), "KS p (набл.)": float(ks.pvalue),
        })
    table = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    if not table.empty:
        table["ΔAIC"] = table["AIC"] - table["AIC"].min()
    best = table["dist"].iloc[0] if not table.empty else None
    return {"table": table, "params": params, "best": best, "n": n}


def fit_by_category(df: pd.DataFrame, value="pct_change", by="category") -> pd.DataFrame:
    #Який закон найкращий за AIC для кожної категорії
    rows = []
    for name, g in df.groupby(by, dropna=True):
        r = fit_distributions(g[value])
        if r["best"] is None:
            continue
        t = r["table"].set_index("dist")
        rows.append({
            "Категорія": str(name), "n": r["n"],
            "Найкращий (AIC)": DIST_LABELS[r["best"]],
            "ΔAIC норм.": t.loc["norm", "ΔAIC"] if "norm" in t.index else np.nan,
            "ΔAIC Стьюдента": t.loc["t", "ΔAIC"] if "t" in t.index else np.nan,
            "ΔAIC Лапласа": t.loc["laplace", "ΔAIC"] if "laplace" in t.index else np.nan,
            "df (Стьюдента)": r["params"].get("t", (np.nan,))[0],
        })
    return pd.DataFrame(rows)


def summary_text(d: dict, fit: dict, label="усіх товарів") -> str:
    #Автоматичний словесний висновок (можна вставляти у звіт як чернетку)
    if fit["best"] is None or np.isnan(d["mean"]):
        return "Недостатньо даних для висновку."
    t = fit["table"].set_index("dist")
    parts = [
        f"Для {label} (n = {int(d['n']):,}".replace(",", "\u00a0") + ") середня місячна зміна ціни становить "
        f"{d['mean']:.2f}% (медіана {d['median']:.2f}%), стандартне відхилення "
        f"{d['std']:.2f} п.п.",
        f"Асиметрія {d['skew']:.2f}, надлишковий ексцес {d['kurt']:.2f}: "
        + ("хвости значно важчі, ніж у нормального розподілу."
           if d["kurt"] > 1 else "суттєвих відхилень хвостів від нормального не видно."),
        f"Найменший AIC має розподіл «{DIST_LABELS[fit['best']]}»"
        + (f" (ΔAIC до нормального: {t.loc['norm', 'ΔAIC']:.0f})." if "norm" in t.index and fit["best"] != "norm" else "."),
    ]
    if "t" in fit["params"]:
        parts.append(f"Оцінка числа ступенів свободи розподілу Стьюдента: ν ≈ {fit['params']['t'][0]:.1f} "
                     "(мале ν означає важкі хвости).")
    return " ".join(parts)


#Графіки
def dark_style(fig: Figure) -> Figure:
    fig.patch.set_facecolor(BG)
    for ax in fig.axes:
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG)
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        ax.title.set_color(FG)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.grid(color=GRID, alpha=0.5)
        leg = ax.get_legend()
        if leg:
            leg.get_frame().set_facecolor(BG)
            leg.get_frame().set_edgecolor(GRID)
            for t in leg.get_texts():
                t.set_color(FG)
    if fig._suptitle is not None:
        fig._suptitle.set_color(FG)
    return fig


def plot_hist_fits(x, fit: dict, title="", clip=(0.5, 99.5)) -> Figure:
    #Гістограма з накладеними щільностями. clip - перцентилі для осі X
    x = clean(x)
    n = len(x)
    fig = Figure(figsize=(8.5, 4.8))
    ax = fig.subplots()
    lo, hi = np.percentile(x, clip) if clip else (x.min(), x.max())
    bins = 80
    width = (hi - lo) / bins
    inside = x[(x >= lo) & (x <= hi)]
    #нормуємо на всю вибірку, щоб площа відповідала щільностям
    ax.hist(inside, bins=bins, range=(lo, hi),
            weights=np.full(len(inside), 1 / (n * width)),
            color="#9aa3b2", edgecolor=BG, label="Дані")
    grid = np.linspace(lo, hi, 600)
    for name, p in fit["params"].items():
        ax.plot(grid, getattr(stats, name).pdf(grid, *p), lw=2,
                color=DIST_COLORS[name], label=DIST_LABELS[name])
    ax.set_xlabel("Місячна зміна ціни, %")
    ax.set_ylabel("Щільність")
    ax.set_title(title + (f"\n(вісь X обрізана за {clip[0]}–{clip[1]} перцентилями)" if clip else ""),
                 fontsize=10)
    ax.legend()
    fig.tight_layout()
    return dark_style(fig)


def qq_points(x, name, params, n_points=1000):
    #Емпіричні та теоретичні квантилі (з додатковою густиною в хвостах)
    x = clean(x)
    n = len(x)
    if n <= 2000:
        probs = (np.arange(1, n + 1) - 0.5) / n
        emp = np.sort(x)
    else:
        pmin = 0.5 / n
        tail = np.logspace(np.log10(pmin), -2, 30)
        probs = np.unique(np.concatenate([tail, np.linspace(0.01, 0.99, n_points),
                                          1 - tail]))
        emp = np.quantile(x, probs)
    theo = getattr(stats, name).ppf(probs, *params)
    return theo, emp


def plot_qq(x, fit: dict, title="") -> Figure:
    #Три QQ-графіки: порівняння з нормальним, Стьюдента, Лапласа
    names = list(fit["params"])
    fig = Figure(figsize=(4.2 * len(names), 4.4))
    axes = np.atleast_1d(fig.subplots(1, len(names)))
    for ax, name in zip(axes, names):
        theo, emp = qq_points(x, name, fit["params"][name])
        ax.scatter(theo, emp, s=8, color=DIST_COLORS[name], alpha=0.7)
        lim = (emp.min() - 0.05 * np.ptp(emp), emp.max() + 0.05 * np.ptp(emp))
        ax.plot(lim, lim, "--", color=FG, lw=1)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(DIST_LABELS[name] + (" ← найкращий" if name == fit["best"] else ""), fontsize=10)
        ax.set_xlabel("Теоретичні квантилі")
    axes[0].set_ylabel("Емпіричні квантилі")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return dark_style(fig)


def plot_box_by_category(df: pd.DataFrame, value="pct_change", by="category") -> Figure:
    #Ящики з вусами за категоріями
    groups = [(str(k), clean(g[value])) for k, g in df.groupby(by)]
    groups = [(k, v) for k, v in groups if len(v) > 0]
    groups.sort(key=lambda kv: np.median(kv[1]))
    fig = Figure(figsize=(8.5, 4.8))
    ax = fig.subplots()
    ax.boxplot([v for _, v in groups], showfliers=False,
               boxprops=dict(color=FG), whiskerprops=dict(color=FG),
               capprops=dict(color=FG), medianprops=dict(color="#ffb000", lw=2))
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([f"{k}\n(n={len(v)})" for k, v in groups], rotation=20, ha="right", fontsize=8)
    ax.axhline(0, color=FG, lw=0.8)
    ax.set_ylabel("Місячна зміна ціни, % (викиди не показано)")
    fig.tight_layout()
    return dark_style(fig)


#Експорт для звіту та презентації
def export_results(df: pd.DataFrame, out_dir="reports/stats", alpha=0.05, n_boot=2000):
    # Зберігає таблиці (CSV) та графіки (PNG) для звіту і слайдів
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = describe_table(df, alpha=alpha, n_boot=n_boot)
    table.to_csv(out / "describe_table.csv", index=False, encoding="utf-8-sig")

    fit = fit_distributions(df["pct_change"])
    fit["table"].to_csv(out / "fit_all.csv", index=False, encoding="utf-8-sig")
    fit_by_category(df).to_csv(out / "fit_by_category.csv", index=False, encoding="utf-8-sig")

    plot_hist_fits(df["pct_change"], fit, "Усі товари").savefig(
        out / "hist_all.png", dpi=200, facecolor=BG)
    plot_qq(df["pct_change"], fit, "Усі товари").savefig(
        out / "qq_all.png", dpi=200, facecolor=BG)
    plot_box_by_category(df).savefig(
        out / "box_by_category.png", dpi=200, facecolor=BG)

    text = summary_text(table.iloc[0].to_dict(), fit)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    return table, fit, text


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/prices.csv"
    data = pd.read_csv(path, parse_dates=["date"])
    _, _, summary = export_results(data)
    print(summary)