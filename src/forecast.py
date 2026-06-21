import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import DATA_DIR, FIGURES_DIR
from src.features import DAILY_NATIONAL_PATH

TEST_DAYS = 28
SEASONAL_PERIOD = 7
METRICS_PATH = DATA_DIR / "forecast_metrics.csv"
FIG_FORECAST = FIGURES_DIR / "fig_07_forecast.png"


def _load_count_series() -> pd.Series:
    df = pd.read_csv(DAILY_NATIONAL_PATH, parse_dates=["date"])
    return df.set_index("date")["count"].astype(float).sort_index()


def _split_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    test = series.iloc[-TEST_DAYS:]
    train = series.iloc[:-TEST_DAYS]
    return train, test


def _seasonal_naive_forecast(series: pd.Series, test_index: pd.DatetimeIndex) -> pd.Series:
    forecasts = []
    for date in test_index:
        lag_date = date - pd.Timedelta(days=SEASONAL_PERIOD)
        forecasts.append(series.loc[lag_date])
    return pd.Series(forecasts, index=test_index, name="seasonal_naive")


def _holt_winters_forecast(train: pd.Series, steps: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add",
        seasonal_periods=SEASONAL_PERIOD,
    ).fit(optimized=True)
    point = model.forecast(steps)
    sim = model.simulate(steps, anchor="end", repetitions=500, random_state=42)
    lower = sim.quantile(0.05, axis=1)
    upper = sim.quantile(0.95, axis=1)
    lower.index = point.index
    upper.index = point.index
    return point, lower, upper


def _mae(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _rmse(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _mape(actual: pd.Series, predicted: pd.Series) -> float:
    mask = actual > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def _compute_metrics(actual: pd.Series, predicted: pd.Series, mase_denom: float) -> dict:
    mae = _mae(actual, predicted)
    return {
        "MAE": mae,
        "RMSE": _rmse(actual, predicted),
        "MAPE": _mape(actual, predicted),
        "MASE": mae / mase_denom if mase_denom > 0 else float("nan"),
    }


def _plot_forecast(
    train: pd.Series,
    test: pd.Series,
    hw_forecast: pd.Series,
    hw_lower: pd.Series,
    hw_upper: pd.Series,
    sn_forecast: pd.Series,
) -> None:
    context = train.iloc[-30:]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(context.index, context.values, color="gray", alpha=0.5, label="Train (last 30d)")
    ax.plot(test.index, test.values, color="black", linewidth=1.5, label="Actual (test)")
    ax.plot(hw_forecast.index, hw_forecast.values, color="C0", linewidth=1.5, label="Holt-Winters forecast")
    ax.fill_between(
        hw_forecast.index,
        hw_lower.values,
        hw_upper.values,
        color="C0",
        alpha=0.2,
        label="Holt-Winters 90% interval",
    )
    ax.plot(sn_forecast.index, sn_forecast.values, color="C1", linestyle="--", label="Seasonal naive")
    ax.set_title("28-day hold-out: alert activations forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Activations")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_FORECAST, dpi=150)
    plt.close(fig)


def _print_health_card(metrics_df: pd.DataFrame, verdict: str) -> None:
    print("\n=== КАРТКА ЗДОРОВ'Я (прогноз) ===")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n{verdict}")
    size_kb = FIG_FORECAST.stat().st_size / 1024 if FIG_FORECAST.exists() else 0
    print(f"\nfigures/: fig_07_forecast.png ({size_kb:.0f} KB)")
    print(f"data/: forecast_metrics.csv")


def _run_self_check(
    train: pd.Series,
    test: pd.Series,
    metrics_df: pd.DataFrame,
    verdict: str,
) -> list[str]:
    failures: list[str] = []

    if len(test) != TEST_DAYS:
        failures.append(f"тест==28 днів (факт: {len(test)})")
    if train.index.max() >= test.index.min():
        failures.append("кінець трейну строго раніше за початок тесту")

    metric_cols = ["MAE", "RMSE", "MAPE", "MASE"]
    for _, row in metrics_df.iterrows():
        for col in metric_cols:
            val = row[col]
            if col == "MASE" and row["model"] == "seasonal_naive":
                continue
            if not np.isfinite(val):
                failures.append(f"{row['model']} {col} не скінченний ({val})")

    if "ПОБИТО" not in verdict and "НЕ ПОБИТО" not in verdict:
        failures.append("вердикт не сформовано")

    if not FIG_FORECAST.exists() or FIG_FORECAST.stat().st_size == 0:
        failures.append("fig_07_forecast.png відсутній або порожній")

    if not METRICS_PATH.exists():
        failures.append("forecast_metrics.csv відсутній")

    return failures


def main() -> None:
    series = _load_count_series()
    train, test = _split_series(series)

    sn_forecast = _seasonal_naive_forecast(series, test.index)
    hw_forecast, hw_lower, hw_upper = _holt_winters_forecast(train, TEST_DAYS)

    sn_metrics = _compute_metrics(test, sn_forecast, mase_denom=_mae(test, sn_forecast))
    sn_metrics["model"] = "seasonal_naive"
    sn_metrics["MASE"] = 1.0

    hw_metrics = _compute_metrics(test, hw_forecast, mase_denom=sn_metrics["MAE"])
    hw_metrics["model"] = "holt_winters"

    metrics_df = pd.DataFrame([sn_metrics, hw_metrics])[["model", "MAE", "RMSE", "MAPE", "MASE"]]
    metrics_df.to_csv(METRICS_PATH, index=False)

    _plot_forecast(train, test, hw_forecast, hw_lower, hw_upper, sn_forecast)

    hw_mase = hw_metrics["MASE"]
    if hw_mase < 1:
        verdict = f"ВЕРДИКТ: baseline ПОБИТО, MASE={hw_mase:.4f}"
    else:
        verdict = (
            f"ВЕРДИКТ: baseline НЕ ПОБИТО, MASE={hw_mase:.4f} "
            f"(модель не краща за seasonal naive — валідний чесний результат)"
        )

    _print_health_card(metrics_df, verdict)
    failures = _run_self_check(train, test, metrics_df, verdict)

    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
