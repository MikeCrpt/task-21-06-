import sys
from pathlib import Path

import pandas as pd
import requests

from src.config import DATA_DIR, DATA_URL, LOCAL_TZ

RAW_PATH = DATA_DIR / "raw.csv"
CLEAN_PATH = DATA_DIR / "clean.csv"

_COL_MAP = {
    "oblast": "oblast",
    "region": "oblast",
    "started_at": "started_at",
    "started": "started_at",
    "siren_start_at": "started_at",
    "finished_at": "finished_at",
    "finished": "finished_at",
    "siren_end_at": "finished_at",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = col.strip().lower()
        if key in _COL_MAP:
            rename[col] = _COL_MAP[key]
    return df.rename(columns=rename)


def download_raw() -> Path:
    if RAW_PATH.exists():
        return RAW_PATH
    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()
    RAW_PATH.write_bytes(response.content)
    return RAW_PATH


def load_clean() -> tuple[pd.DataFrame, int]:
    path = download_raw()
    df = pd.read_csv(path)
    print("=== RAW COLUMNS ===")
    print(list(df.columns))
    print("=== RAW SAMPLE (3 rows) ===")
    print(df.head(3).to_string(index=False))

    rows_before = len(df)
    df = _normalize_columns(df)

    required = ["oblast", "started_at", "finished_at"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns after mapping: {missing_cols}")

    df["started_raw"] = df["started_at"].astype(str)
    started = pd.to_datetime(df["started_at"], utc=True).dt.tz_convert(LOCAL_TZ)
    finished = pd.to_datetime(df["finished_at"], utc=True).dt.tz_convert(LOCAL_TZ)

    df = df.assign(
        started=started,
        finished=finished,
        duration_min=(finished - started).dt.total_seconds() / 60.0,
        hour=started.dt.hour,
    )

    df = df.dropna(subset=["oblast", "started", "finished", "duration_min"])
    df = df[df["finished"] > df["started"]]
    df = df.drop_duplicates()
    df["is_extreme"] = df["duration_min"] > 1440

    df.to_csv(CLEAN_PATH, index=False)
    return df, rows_before


def _print_health_card(df: pd.DataFrame, rows_before: int) -> None:
    rows_after = len(df)
    date_min = df["started"].min()
    date_max = df["started"].max()
    regions = sorted(df["oblast"].dropna().unique())

    print("\n=== КАРТКА ЗДОРОВ'Я (дані) ===")
    print(f"рядків до чистки:  {rows_before}")
    print(f"рядків після:      {rows_after}")
    print(f"діапазон дат:      {date_min} — {date_max}")
    print(f"областей:          {len(regions)}")
    print("список областей:")
    for r in regions:
        print(f"  - {r}")

    sample = df.sample(n=min(5, len(df)), random_state=42)
    print("\n5 випадкових рядків [started(сирий)|started(Kyiv)|finished(Kyiv)|duration_min|година]:")
    for _, row in sample.iterrows():
        print(
            f"  {row['started_raw']}"
            f" | {row['started']}"
            f" | {row['finished']}"
            f" | {row['duration_min']:.1f}"
            f" | {int(row['hour'])}"
        )


def _run_self_check(df: pd.DataFrame) -> list[str]:
    failures: list[str] = []

    if not (df["duration_min"] >= 0).all():
        failures.append("duration_min >= 0")

    if not df["hour"].between(0, 23).all():
        failures.append("години 0..23")

    n_regions = df["oblast"].nunique()
    if not (20 <= n_regions <= 30):
        failures.append(f"20<=областей<=30 (факт: {n_regions})")

    earliest_year = int(df["started"].min().year)
    if earliest_year != 2022:
        failures.append(f"найраніший рік==2022 (факт: {earliest_year})")

    night_mask = df["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5])
    day_mask = df["hour"].isin([13, 14, 15, 16, 17])
    night_n = int(night_mask.sum())
    day_n = int(day_mask.sum())
    night_share = night_n / len(df) if len(df) else 0.0
    day_share = day_n / len(df) if len(df) else 0.0

    print("\n=== TZ-ПЕРЕВІРКА ===")
    print(f"ніч (22:00–06:00 Kyiv): {night_n} ({night_share:.1%})")
    print(f"день (13:00–17:00 Kyiv): {day_n} ({day_share:.1%})")
    if night_n <= day_n:
        print("⚠ МОЖЛИВИЙ TZ-ЗСУВ — звір вручну")

    return failures


def main() -> None:
    df, rows_before = load_clean()
    _print_health_card(df, rows_before)
    failures = _run_self_check(df)

    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
