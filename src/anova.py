import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd


CATEGORY_UA = {
    "cereals and tubers": "Зернові та бульби",
    "milk and dairy": "Молочні продукти",
    "meat, fish and eggs": "М’ясо, риба та яйця",
    "oil and fats": "Олії та жири",
    "vegetables and fruits": "Овочі та фрукти",
    "pulses and nuts": "Бобові та горіхи",
    "miscellaneous food": "Інші продукти",
}
MONTHS_UA = ["січень", "лютий", "березень", "квітень", "травень", "червень",
             "липень", "серпень", "вересень", "жовтень", "листопад", "грудень"]
TUKEY_COLUMNS = {
    "group1": "Група 1", "group2": "Група 2", "meandiff": "Різниця середніх",
    "p-adj": "p (скоригований)", "lower": "Нижня межа", "upper": "Верхня межа",
    "reject": "Різниця значуща",
}


def fmt_p(p) -> str:
    """p-значення для показу: дуже малі як < 0,001."""
    p = float(p)
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def monthly_by_category(prices: pd.DataFrame) -> pd.DataFrame:
    """Одне медіанне значення зміни ціни на категорію та місяць."""
    df = prices.copy()
    df["date"] = pd.to_datetime(df["date"])
    return (
        df.dropna(subset=["pct_change"])
        .groupby(["category", "date"], as_index=False)["pct_change"]
        .median()
    )


def monthly_overall(agg: pd.DataFrame) -> pd.DataFrame:
    """Одне значення на дату: для аналізу сезонності."""
    out = agg.groupby("date", as_index=False)["pct_change"].median()
    out["month"] = out["date"].dt.month
    return out


def compare_groups(df: pd.DataFrame, group: str, alpha: float = 0.05):
    """ANOVA, Левен, Шапіро–Вілк, Краскел–Уолліс, Тьюкі. None, якщо даних замало."""
    data = df.dropna(subset=["pct_change", group])
    grouped = list(data.groupby(group, observed=True))
    if len(grouped) < 2 or min(len(g) for _, g in grouped) < 3:
        return None

    samples = [g["pct_change"].to_numpy() for _, g in grouped]
    f_stat, anova_p = stats.f_oneway(*samples)
    _, levene_p = stats.levene(*samples)
    _, kruskal_p = stats.kruskal(*samples)

    rows = []
    for (name, _), s in zip(grouped, samples):
        w, p = stats.shapiro(s)
        rows.append({
            "Група": str(name),
            "Спостережень": len(s),
            "W (Шапіро–Вілк)": round(float(w), 3),
            "p (Шапіро–Вілк)": fmt_p(p),
            "Нормальний розподіл": "Так" if p > alpha else "Ні",
        })

    table = pairwise_tukeyhsd(
        data["pct_change"].to_numpy(), data[group].astype(str).to_numpy(), alpha=alpha
    ).summary().data

    tukey_df = pd.DataFrame(table[1:], columns=table[0])
    tukey_df["p-adj"] = tukey_df["p-adj"].astype(float).map(fmt_p)
    tukey_df["reject"] = tukey_df["reject"].map({True: "Так", False: "Ні"})
    tukey_df = tukey_df.rename(columns=TUKEY_COLUMNS)

    summary = (
        data.groupby(group, as_index=False, observed=True)["pct_change"]
        .agg(**{"Кількість": "count", "Середнє, %": "mean", "Медіана, %": "median",
                "Стандартне відхилення": "std"})
        .rename(columns={group: "Група"})
    )
    return {
        "f_stat": float(f_stat),
        "anova_p": float(anova_p),
        "levene_p": float(levene_p),
        "kruskal_p": float(kruskal_p),
        "shapiro_df": pd.DataFrame(rows),
        "tukey_df": tukey_df,
        "summary_df": summary,
    }


def run_all_anova(prices: pd.DataFrame, alpha: float = 0.05) -> dict:
    by_cat = monthly_by_category(prices)
    by_cat["category"] = by_cat["category"].map(CATEGORY_UA).fillna(by_cat["category"])
    by_date = monthly_overall(by_cat)
    by_date["month"] = pd.Categorical.from_codes(
        by_date["month"] - 1, categories=MONTHS_UA, ordered=True)
    return {
        "category": (by_cat, compare_groups(by_cat, "category", alpha)),
        "month": (by_date, compare_groups(by_date, "month", alpha)),
    }