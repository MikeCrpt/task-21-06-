import sys

import pandas as pd

from src.config import DATA_DIR, LOCAL_TZ
from src.data import CLEAN_PATH

DAILY_NATIONAL_PATH = DATA_DIR / "daily_national.csv"
DAILY_BY_REGION_PATH = DATA_DIR / "daily_by_region.csv"


def _load_clean() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_PATH)
    df["started"] = pd.to_datetime(df["started"], utc=True).dt.tz_convert(LOCAL_TZ)
    df["finished"] = pd.to_datetime(df["finished"], utc=True).dt.tz_convert(LOCAL_TZ)
    return df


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
            d = day.date()
            out[d] = out.get(d, 0.0) + mins
        day += pd.Timedelta(days=1)
    return out


def build_daily_series(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    start_dates = df["started"].dt.date
    date_min = start_dates.min()
    date_max = max(start_dates.max(), df["finished"].dt.date.max())
    all_dates = pd.date_range(date_min, date_max, freq="D").date
    n_regions = df["oblast"].nunique()

    count_by_date = df.groupby(start_dates).size().to_dict()

    minutes_by_region_date: dict[tuple, float] = {}
    for oblast, started, finished in zip(df["oblast"], df["started"], df["finished"], strict=True):
        for d, mins in _alert_minutes_by_date(started, finished).items():
            key = (d, oblast)
            minutes_by_region_date[key] = minutes_by_region_date.get(key, 0.0) + mins

    minutes_by_date: dict = {}
    for (d, _oblast), mins in minutes_by_region_date.items():
        capped = min(mins, 1440.0)
        minutes_by_date[d] = minutes_by_date.get(d, 0.0) + capped

    national = pd.DataFrame(
        {
            "date": all_dates,
            "count": [count_by_date.get(d, 0) for d in all_dates],
            "minutes": [minutes_by_date.get(d, 0.0) for d in all_dates],
        }
    )

    region_counts = (
        df.groupby([start_dates, "oblast"]).size().unstack(fill_value=0)
    )
    region_index = pd.Index(all_dates, name="date")
    region_counts = region_counts.reindex(region_index, fill_value=0)
    region_counts.index.name = "date"
    region_counts = region_counts.reset_index()
    region_counts["date"] = region_counts["date"].astype("object")

    national.to_csv(DAILY_NATIONAL_PATH, index=False)
    region_counts.to_csv(DAILY_BY_REGION_PATH, index=False)

    return national, region_counts, n_regions


def _print_health_card(national: pd.DataFrame) -> None:
    print("\n=== КАРТКА ЗДОРОВ'Я (ряди) ===")
    print(f"daily_national shape:   {national.shape}")
    region_cols = pd.read_csv(DAILY_BY_REGION_PATH, nrows=0).columns.tolist()
    n_dates = len(national)
    n_regions = len(region_cols) - 1
    print(f"daily_by_region shape:  ({n_dates}, {n_regions + 1})  [date + {n_regions} областей]")

    print("\nперші 3 рядки national:")
    print(national.head(3).to_string(index=False))
    print("\nостанні 3 рядки national:")
    print(national.tail(3).to_string(index=False))

    max_row = national.loc[national["count"].idxmax()]
    print(
        f"\nдень з max count: {max_row['date']} "
        f"(count={int(max_row['count'])}, minutes={max_row['minutes']:.1f})"
    )


def _run_self_check(national: pd.DataFrame, n_regions: int) -> list[str]:
    failures: list[str] = []

    dates = pd.to_datetime(national["date"])
    expected_len = (dates.max() - dates.min()).days + 1
    if len(national) != expected_len:
        failures.append(f"дати суцільні (очікувано {expected_len}, факт {len(national)})")
    elif not (dates.diff().dropna() == pd.Timedelta(days=1)).all():
        failures.append("дати суцільні (є прогалини)")

    if not (national["count"] >= 0).all():
        failures.append("count >= 0")
    if not (national["minutes"] >= 0).all():
        failures.append("minutes >= 0")

    max_minutes_allowed = 1440 * n_regions
    over = national["minutes"] > max_minutes_allowed
    if over.any():
        failures.append(
            f"minutes/добу <= 1440*к-сть областей "
            f"(макс факт {national['minutes'].max():.1f}, ліміт {max_minutes_allowed})"
        )

    if national.isna().any().any():
        failures.append("без NaN")

    region_df = pd.read_csv(DAILY_BY_REGION_PATH)
    if region_df.isna().any().any():
        failures.append("daily_by_region без NaN")

    return failures


def main() -> None:
    df = _load_clean()
    national, _region, n_regions = build_daily_series(df)
    _print_health_card(national)
    failures = _run_self_check(national, n_regions)

    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
