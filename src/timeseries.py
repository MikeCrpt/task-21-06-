import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

from src.config import DATA_DIR, FIGURES_DIR
from src.features import DAILY_NATIONAL_PATH

FIG_STL = FIGURES_DIR / "fig_05_stl.png"
FIG_ACF_PACF = FIGURES_DIR / "fig_06_acf_pacf.png"
DIAG_PATH = DATA_DIR / "timeseries_diag.csv"


def _load_count_series() -> pd.Series:
    df = pd.read_csv(DAILY_NATIONAL_PATH, parse_dates=["date"])
    series = df.set_index("date")["count"].astype(float).sort_index()
    return series


def run_adf(series: pd.Series) -> dict:
    result = adfuller(series.dropna(), autolag="AIC")
    stat, pvalue, usedlag, nobs, crit, icbest = result
    if pvalue < 0.05:
        conclusion = (
            f"ADF p={pvalue:.4f} < 0.05: ряд статистично стаціонарний "
            f"(відхиляємо гіпотезу про одиничний корінь)."
        )
        stationary = True
    else:
        conclusion = (
            f"ADF p={pvalue:.4f} >= 0.05: ряд нестаціонарний "
            f"(є тренд або структурні зміни; одиничний корінь не відхилено)."
        )
        stationary = False
    return {
        "stat": stat,
        "pvalue": pvalue,
        "usedlag": usedlag,
        "nobs": nobs,
        "crit": crit,
        "conclusion": conclusion,
        "stationary": stationary,
    }


def _seasonal_strength(seasonal: np.ndarray, resid: np.ndarray) -> float:
    var_resid = float(np.var(resid, ddof=0))
    var_mix = float(np.var(seasonal + resid, ddof=0))
    if var_mix == 0:
        return 0.0
    return max(0.0, 1.0 - var_resid / var_mix)


def _describe_seasonality(strength: float, seasonal: np.ndarray) -> str:
    seasonal_std = float(np.std(seasonal, ddof=0))
    if strength < 0.2:
        label = "слабка"
    elif strength < 0.5:
        label = "помірна, але не домінує"
    else:
        label = "сильна"

    return (
        f"Тижнева сезонність (STL, period=7): {label}. "
        f"Індекс сили сезонності = {strength:.2f} (0=немає, 1=повна); "
        f"амплітуда сезонної складової ≈ ±{seasonal_std:.1f} activations/день."
    )


def plot_stl(series: pd.Series) -> tuple[float, np.ndarray]:
    stl = STL(series, period=7, robust=True).fit()
    strength = _seasonal_strength(stl.seasonal.values, stl.resid.values)

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(series.index, series.values, linewidth=0.8)
    axes[0].set_ylabel("Observed")
    axes[0].set_title("STL decomposition (period=7) — daily activations")

    axes[1].plot(series.index, stl.trend, color="C1", linewidth=1.2)
    axes[1].set_ylabel("Trend")

    axes[2].plot(series.index, stl.seasonal, color="C2", linewidth=0.9)
    axes[2].set_ylabel("Seasonal")

    axes[3].plot(series.index, stl.resid, color="C3", linewidth=0.6, alpha=0.8)
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(FIG_STL, dpi=150)
    plt.close(fig)
    return strength, stl.seasonal.values


def plot_acf_pacf(series: pd.Series) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    plot_acf(series.dropna(), lags=40, ax=axes[0])
    axes[0].set_title("ACF — daily activations (lags=40)")
    plot_pacf(series.dropna(), lags=40, ax=axes[1], method="ywm")
    axes[1].set_title("PACF — daily activations (lags=40)")
    fig.tight_layout()
    fig.savefig(FIG_ACF_PACF, dpi=150)
    plt.close(fig)


def _print_health_card(adf: dict, seasonality_text: str) -> None:
    print("\n=== ADF ===")
    print(f"statistic = {adf['stat']:.4f}, p-value = {adf['pvalue']:.4f}, lags = {adf['usedlag']}")
    print(adf["conclusion"])

    print("\n=== КАРТКА ЗДОРОВ'Я (діагностика) ===")
    print(seasonality_text)
    print("\nfigures/:")
    for p in (FIG_STL, FIG_ACF_PACF):
        size_kb = p.stat().st_size / 1024 if p.exists() else 0
        print(f"  - {p.name} ({size_kb:.0f} KB)")


def _run_self_check() -> list[str]:
    failures: list[str] = []
    for p in (FIG_STL, FIG_ACF_PACF):
        if not p.exists():
            failures.append(f"відсутній {p.name}")
        elif p.stat().st_size == 0:
            failures.append(f"порожній {p.name}")
    return failures


def main() -> None:
    series = _load_count_series()
    adf = run_adf(series)
    strength, seasonal = plot_stl(series)
    plot_acf_pacf(series)
    seasonality_text = _describe_seasonality(strength, seasonal)

    pd.DataFrame(
        [
            {
                "adf_stat": adf["stat"],
                "adf_pvalue": adf["pvalue"],
                "adf_lags": adf["usedlag"],
                "adf_conclusion": adf["conclusion"],
                "seasonal_strength": strength,
                "seasonal_label": seasonality_text.split(":")[1].split(".")[0].strip(),
                "seasonal_text": seasonality_text,
            }
        ]
    ).to_csv(DIAG_PATH, index=False)

    _print_health_card(adf, seasonality_text)
    failures = _run_self_check()

    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
