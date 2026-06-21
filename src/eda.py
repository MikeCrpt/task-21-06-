import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATA_DIR, FIGURES_DIR, LOCAL_TZ
from src.data import CLEAN_PATH
from src.features import DAILY_BY_REGION_PATH, DAILY_NATIONAL_PATH

WEEKDAY_NAMES_UK = {
    0: "понеділок",
    1: "вівторок",
    2: "середа",
    3: "четвер",
    4: "п'ятниця",
    5: "субота",
    6: "неділя",
}

FIG_PATHS = [
    FIGURES_DIR / "fig_01_trend.png",
    FIGURES_DIR / "fig_02_heatmap_hour_weekday.png",
    FIGURES_DIR / "fig_03_top_regions.png",
    FIGURES_DIR / "fig_04_monthly.png",
]
EDA_SUMMARY_PATH = DATA_DIR / "eda_summary.csv"


def _load_national() -> pd.DataFrame:
    df = pd.read_csv(DAILY_NATIONAL_PATH, parse_dates=["date"])
    return df.sort_values("date")


def _load_clean() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_PATH)
    df["started"] = pd.to_datetime(df["started"], utc=True).dt.tz_convert(LOCAL_TZ)
    if "hour" not in df.columns:
        df["hour"] = df["started"].dt.hour
    df["weekday"] = df["started"].dt.weekday
    return df


def plot_trend(national: pd.DataFrame) -> Path:
    out = FIG_PATHS[0]
    df = national.copy()
    df["ma7"] = df["count"].rolling(7, min_periods=1).mean()
    df["ma30"] = df["count"].rolling(30, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["date"], df["count"], alpha=0.35, linewidth=0.8, label="Daily activations")
    ax.plot(df["date"], df["ma7"], linewidth=1.5, label="7-day moving average")
    ax.plot(df["date"], df["ma30"], linewidth=1.5, label="30-day moving average")
    ax.set_title("Daily alert activations (national)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Activations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_heatmap_hour_weekday(clean: pd.DataFrame) -> tuple[Path, int, int]:
    out = FIG_PATHS[1]
    date_range = pd.date_range(
        clean["started"].min().normalize(),
        clean["started"].max().normalize(),
        freq="D",
    )
    weekday_counts = date_range.to_series().dt.weekday.value_counts().to_dict()

    grouped = clean.groupby(["weekday", "hour"]).size().reset_index(name="total")
    grouped["mean"] = grouped.apply(
        lambda r: r["total"] / weekday_counts.get(r["weekday"], 1), axis=1
    )
    heatmap_data = grouped.pivot(index="hour", columns="weekday", values="mean").fillna(0)

    weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    heatmap_data.columns = [weekday_labels[int(c)] for c in heatmap_data.columns]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        heatmap_data,
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Mean activations"},
    )
    ax.set_title("Mean activations by hour and weekday")
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Hour of day (Kyiv)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

    peak_row = grouped.loc[grouped["mean"].idxmax()]
    return out, int(peak_row["weekday"]), int(peak_row["hour"])


def plot_top_regions() -> Path:
    out = FIG_PATHS[2]
    region_daily = pd.read_csv(DAILY_BY_REGION_PATH)
    region_cols = [c for c in region_daily.columns if c != "date"]
    totals = region_daily[region_cols].sum().sort_values(ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(10, 6))
    totals.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Top 12 regions by alert activations")
    ax.set_xlabel("Total activations")
    ax.set_ylabel("Region")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_monthly(national: pd.DataFrame) -> Path:
    out = FIG_PATHS[3]
    monthly = national.set_index("date")["count"].resample("ME").sum()

    fig, ax = plt.subplots(figsize=(10, 5))
    monthly.plot(kind="bar", ax=ax, color="coral", width=0.8)
    ax.set_title("Monthly alert activations")
    ax.set_xlabel("Month")
    ax.set_ylabel("Activations")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _print_health_card(peak_weekday: int, peak_hour: int) -> None:
    weekday_uk = WEEKDAY_NAMES_UK[peak_weekday]
    print("\n=== КАРТКА ЗДОРОВ'Я (EDA) ===")
    print(f"Пік активності: {weekday_uk} о {peak_hour}:00")
    print("\nfigures/:")
    for p in FIG_PATHS:
        size_kb = p.stat().st_size / 1024 if p.exists() else 0
        print(f"  - {p.name} ({size_kb:.0f} KB)")


def _run_self_check() -> list[str]:
    failures: list[str] = []
    if len(FIG_PATHS) != 4:
        failures.append("очікувано 4 PNG")
    for p in FIG_PATHS:
        if not p.exists():
            failures.append(f"відсутній {p.name}")
        elif p.stat().st_size == 0:
            failures.append(f"порожній {p.name}")
    return failures


def main() -> None:
    national = _load_national()
    clean = _load_clean()

    plot_trend(national)
    _, peak_weekday, peak_hour = plot_heatmap_hour_weekday(clean)
    plot_top_regions()
    plot_monthly(national)

    pd.DataFrame(
        [
            {
                "peak_weekday": WEEKDAY_NAMES_UK[peak_weekday],
                "peak_hour": peak_hour,
                "peak_text": f"{WEEKDAY_NAMES_UK[peak_weekday]} о {peak_hour}:00",
            }
        ]
    ).to_csv(EDA_SUMMARY_PATH, index=False)

    _print_health_card(peak_weekday, peak_hour)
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
