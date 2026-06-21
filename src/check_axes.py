"""Тимчасовий скрипт перевірок перед heatmap — поза run.py."""

import sys

import numpy as np
import pandas as pd

from src.config import LOCAL_TZ
from src.data import CLEAN_PATH, load_clean

EXCLUDED_HINTS = ("luhans", "crimea", "krym", "autonomous republic")
FRONT_HINTS = ("donetsk", "kharkiv", "zaporiz", "kherson", "mykolaiv", "sumsk")


def _load_data() -> pd.DataFrame:
    if CLEAN_PATH.exists():
        df = pd.read_csv(CLEAN_PATH)
        df["started"] = pd.to_datetime(df["started"], utc=True).dt.tz_convert(LOCAL_TZ)
        df["finished"] = pd.to_datetime(df["finished"], utc=True).dt.tz_convert(LOCAL_TZ)
        if "duration_min" not in df.columns:
            df["duration_min"] = (df["finished"] - df["started"]).dt.total_seconds() / 60.0
        return df
    df, _ = load_clean()
    return df


def _is_excluded(oblast: str) -> bool:
    low = oblast.lower()
    return any(h in low for h in EXCLUDED_HINTS)


def _alert_minutes_by_date(started: pd.Timestamp, finished: pd.Timestamp) -> dict:
    out: dict = {}
    day = started.normalize()
    last_day = finished.normalize()
    while day <= last_day:
        day_end = day + pd.Timedelta(days=1)
        overlap_start = max(started, day)
        overlap_end = min(finished, day_end)
        if overlap_end > overlap_start:
            mins = (overlap_end - overlap_start).total_seconds() / 60.0
            mins = min(mins, 1440.0)
            out[day.date()] = out.get(day.date(), 0.0) + mins
        day += pd.Timedelta(days=1)
    return out


def _calendar_days(date_min, date_max) -> list:
    return list(pd.date_range(date_min, date_max, freq="D").date)


def _year_days(all_dates: list, year: int) -> list:
    return [d for d in all_dates if d.year == year]


def _region_metrics(
    sub: pd.DataFrame,
    all_dates: list,
) -> dict:
    n_days = len(all_dates)
    daily_minutes = {d: 0.0 for d in all_dates}
    for started, finished in zip(sub["started"], sub["finished"], strict=True):
        for d, mins in _alert_minutes_by_date(started, finished).items():
            if d in daily_minutes:
                daily_minutes[d] = min(daily_minutes[d] + mins, 1440.0)

    daily_share_pct = [daily_minutes[d] / 1440.0 * 100.0 for d in all_dates]
    days_with_alert = sum(1 for d in all_dates if daily_minutes[d] > 0)

    return {
        "load_pct": float(np.mean(daily_share_pct)),
        "days_with_alert": int(days_with_alert),
        "days_with_alert_pct": days_with_alert / n_days * 100.0 if n_days else 0.0,
        "activations_per_day": len(sub) / n_days if n_days else 0.0,
        "median_dur_h": float(sub["duration_min"].median() / 60.0) if len(sub) else 0.0,
    }


def _load_pct_for_dates(sub: pd.DataFrame, dates: list) -> float:
    if not dates:
        return float("nan")
    metrics = _region_metrics(sub, dates)
    return metrics["load_pct"]


def _split_excluded(oblasts: list[str]) -> tuple[list[str], list[str], list[str]]:
    excluded = [o for o in oblasts if _is_excluded(o)]
    in_data_missing = []
    for hint in ("crimea", "krym"):
        if not any(hint in o.lower() for o in oblasts):
            in_data_missing.append(f"Crimea/AR Krym ({hint}) — немає в clean.csv")
    included = [o for o in oblasts if o not in excluded]
    return included, excluded, in_data_missing


def _check_axes_independence(df: pd.DataFrame) -> tuple[float, str]:
    r = df["load_pct"].corr(df["days_with_alert_pct"], method="pearson")
    if abs(r) > 0.9:
        verdict = f"⚠ ОСІ ДУБЛЮЮТЬСЯ, друга вісь не додає інформації (r={r:.3f})"
    else:
        verdict = f"осі незалежні, дві осі виправдані (r={r:.3f})"
    return r, verdict


def _check_ranking_stability(
    full_df: pd.DataFrame,
    included: list[str],
    all_dates: list,
) -> tuple[float, str]:
    dates_2022 = _year_days(all_dates, 2022)
    dates_2024 = _year_days(all_dates, 2024)

    rows = []
    for oblast in included:
        sub = full_df[full_df["oblast"] == oblast]
        rows.append(
            {
                "oblast": oblast,
                "load_2022": _load_pct_for_dates(sub, dates_2022),
                "load_2024": _load_pct_for_dates(sub, dates_2024),
            }
        )
    yr = pd.DataFrame(rows)
    spearman = yr["load_2022"].corr(yr["load_2024"], method="spearman")

    front_in_top_2022 = sum(
        1 for _, r in yr.nlargest(max(3, len(included) // 3), "load_2022").iterrows()
        if any(h in r["oblast"].lower() for h in FRONT_HINTS)
    )
    front_in_top_2024 = sum(
        1 for _, r in yr.nlargest(max(3, len(included) // 3), "load_2024").iterrows()
        if any(h in r["oblast"].lower() for h in FRONT_HINTS)
    )
    n_top = max(3, len(included) // 3)
    front_stable = front_in_top_2022 >= 2 and front_in_top_2024 >= 2

    if spearman >= 0.85 and front_stable:
        verdict = (
            f"ранжування стабільне (Spearman={spearman:.3f}, фронт у топ-{n_top} "
            f"і в 2022 і в 2024) → теплокарту можна на повному періоді"
        )
    else:
        verdict = (
            f"ранжування нестабільне (Spearman={spearman:.3f}) → "
            f"лише ковзне вікно, підпис 'поточний режим'"
        )
    return spearman, verdict


def _print_health_card(
    results: pd.DataFrame,
    excluded: list[str],
    missing_notes: list[str],
    corr_verdict: str,
    stability_verdict: str,
    n_period_days: int,
) -> None:
    print("\n=== КАРТКА ЗДОРОВ'Я (перевірки осей) ===")
    print(f"Період: {n_period_days} календарних днів (єдиний знаменник для всіх областей)")
    if excluded:
        print(f"Виключено з розрахунку: {', '.join(excluded)}")
    for note in missing_notes:
        print(f"  {note}")

    print(
        "\n"
        + results.to_string(
            index=False,
            formatters={
                "load_pct": lambda x: f"{x:.2f}",
                "days_with_alert": lambda x: f"{int(x)}",
                "days_with_alert_pct": lambda x: f"{x:.2f}",
                "activations_per_day": lambda x: f"{x:.3f}",
                "median_dur_h": lambda x: f"{x:.2f}",
            },
        )
    )

    print("\n--- ПЕРЕВІРКА 1 (незалежність осей) ---")
    print(corr_verdict)
    print("\n--- ПЕРЕВІРКА 2 (стабільність у часі) ---")
    print(stability_verdict)


def _run_self_check(
    results: pd.DataFrame,
    excluded: list[str],
    n_period_days: int,
) -> list[str]:
    failures: list[str] = []
    if not ((results["load_pct"] >= 0) & (results["load_pct"] <= 100)).all():
        failures.append("load_pct не в межах 0..100")
    if not ((results["days_with_alert_pct"] >= 0) & (results["days_with_alert_pct"] <= 100)).all():
        failures.append("days_with_alert_pct не в межах 0..100")
    if (results["days_with_alert"] > n_period_days).any():
        failures.append("days_with_alert > загальної к-сті днів періоду")
    if results.isna().any().any():
        failures.append("є NaN у таблиці")
    if not excluded:
        failures.append("Luhanska oblast не позначена як виключена (очікується в excluded)")
    return failures


def main() -> None:
    df = _load_data()
    all_oblasts = sorted(df["oblast"].unique())
    included, excluded, missing_notes = _split_excluded(all_oblasts)

    date_min = df["started"].dt.date.min()
    date_max = max(df["started"].dt.date.max(), df["finished"].dt.date.max())
    all_dates = _calendar_days(date_min, date_max)
    n_period_days = len(all_dates)

    rows = []
    for oblast in included:
        sub = df[df["oblast"] == oblast]
        m = _region_metrics(sub, all_dates)
        rows.append({"oblast": oblast, **m})

    results = pd.DataFrame(rows).sort_values("load_pct", ascending=False).reset_index(drop=True)

    _, corr_verdict = _check_axes_independence(results)
    _, stability_verdict = _check_ranking_stability(df, included, all_dates)

    _print_health_card(
        results, excluded, missing_notes, corr_verdict, stability_verdict, n_period_days
    )

    failures = _run_self_check(results, excluded, n_period_days)
    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
