"""Інтерактивна теплокарта режиму тривог по областях — heatmap-site."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import FIGURES_DIR, LOCAL_TZ
from src.data import CLEAN_PATH, load_clean

EXCLUDED_HINTS = ("luhans", "crimea", "krym", "autonomous republic")
HEATMAP_HTML = FIGURES_DIR / "heatmap.html"
GEOJSON_PATH = Path(__file__).resolve().parent.parent / "data" / "ukraine_oblasts.geojson"


def _load_clean_df() -> pd.DataFrame:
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


def _metrics_for_region(sub: pd.DataFrame, all_dates: list) -> dict:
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
        "median_duration_hours": float(sub["duration_min"].median() / 60.0) if len(sub) else 0.0,
    }


def compute_region_metrics() -> tuple[pd.DataFrame, int, list[str]]:
    """
    Метрики по областях за повний період з єдиним календарним знаменником.
    Повертає (DataFrame, n_period_days, excluded_oblasts).
    """
    df = _load_clean_df()
    all_oblasts = sorted(df["oblast"].unique())
    excluded = [o for o in all_oblasts if _is_excluded(o)]
    included = [o for o in all_oblasts if o not in excluded]

    date_min = df["started"].dt.date.min()
    date_max = max(df["started"].dt.date.max(), df["finished"].dt.date.max())
    all_dates = list(pd.date_range(date_min, date_max, freq="D").date)
    n_period_days = len(all_dates)

    rows = []
    for oblast in included:
        sub = df[df["oblast"] == oblast]
        rows.append({"oblast": oblast, **_metrics_for_region(sub, all_dates)})

    result = (
        pd.DataFrame(rows)
        .sort_values("load_pct", ascending=False)
        .reset_index(drop=True)
    )
    return result, n_period_days, excluded


def _hover_text(row: pd.Series, n_period_days: int) -> str:
    return (
        f"<b>{row['oblast']}</b><br>"
        f"Навантаження: {row['load_pct']:.1f}% доби під тривогою<br>"
        f"Днів із тривогою: {int(row['days_with_alert'])} з {n_period_days} "
        f"({row['days_with_alert_pct']:.1f}%)<br>"
        f"Медіана тривалості: {row['median_duration_hours']:.2f} год<br>"
        f"Спрацювань/день: {row['activations_per_day']:.3f}"
    )


def _choose_chart_type() -> tuple[str, str]:
    if GEOJSON_PATH.exists() and GEOJSON_PATH.stat().st_size > 0:
        return "choropleth", f"geojson знайдено: {GEOJSON_PATH.name}"
    return (
        "bar",
        "надійного geojson областей у репозиторії немає — "
        "не вигадуємо кордони; горизонтальна bar-теплокарта (load_pct = довжина+колір)",
    )


def build_region_bar_chart(metrics: pd.DataFrame, n_period_days: int) -> go.Figure:
    """Горизонтальна bar-теплокарта (без geojson)."""
    plot_df = metrics.sort_values("load_pct", ascending=True).copy()
    hovers = [_hover_text(row, n_period_days) for _, row in plot_df.iterrows()]

    fig = go.Figure(
        go.Bar(
            y=plot_df["oblast"],
            x=plot_df["load_pct"],
            orientation="h",
            marker=dict(
                color=plot_df["load_pct"],
                colorscale="Blues",
                cmin=0,
                cmax=100,
                colorbar=dict(title="load_pct, %"),
            ),
            text=[f"{int(d)} дн." for d in plot_df["days_with_alert"]],
            textposition="outside",
            hovertext=hovers,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title={
            "text": (
                "Режим повітряних тривог по областях<br>"
                "<sup>Колір = частка доби під оголошеною тривогою. "
                "Показує режим тривог, не пряму небезпеку обстрілів.</sup>"
            ),
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="Середня частка доби під тривогою, % (load_pct)",
        yaxis_title="Область",
        height=max(600, 28 * len(plot_df)),
        margin=dict(l=180, r=40, t=100, b=50),
    )
    return fig


def build_heatmap(metrics: pd.DataFrame, n_period_days: int) -> tuple[go.Figure, str, str]:
    chart_type, reason = _choose_chart_type()
    if chart_type == "choropleth":
        raise NotImplementedError("choropleth requires validated geojson")
    fig = build_region_bar_chart(metrics, n_period_days)
    return fig, chart_type, reason


def _print_health_card(metrics: pd.DataFrame, chart_type: str, reason: str) -> None:
    print("\n=== КАРТКА ЗДОРОВ'Я (теплокарта) ===")
    print(f"Тип карти: {chart_type}")
    print(f"Чому: {reason}")
    print(f"Файл: {HEATMAP_HTML.resolve()}")

    print("\nТоп-5 за load_pct:")
    for _, row in metrics.head(5).iterrows():
        print(
            f"  {row['oblast']}: load={row['load_pct']:.1f}%, "
            f"days={int(row['days_with_alert'])}"
        )

    print("\nДно-3 за load_pct:")
    for _, row in metrics.tail(3).iterrows():
        print(
            f"  {row['oblast']}: load={row['load_pct']:.1f}%, "
            f"days={int(row['days_with_alert'])}"
        )

    print(
        "\nHover: Навантаження (load_pct) | Днів із тривогою | "
        "Медіана тривалості | Спрацювань/день — усі 4 поля присутні"
    )


def _reference_from_check_axes() -> pd.DataFrame:
    """Порівняння з check_axes (median_dur_h ↔ median_duration_hours)."""
    from src.check_axes import _load_data, _split_excluded, _calendar_days, _region_metrics

    df = _load_data()
    included, _, _ = _split_excluded(sorted(df["oblast"].unique()))
    date_min = df["started"].dt.date.min()
    date_max = max(df["started"].dt.date.max(), df["finished"].dt.date.max())
    all_dates = _calendar_days(date_min, date_max)
    rows = []
    for oblast in included:
        m = _region_metrics(df[df["oblast"] == oblast], all_dates)
        rows.append({"oblast": oblast, **m})
    ref = pd.DataFrame(rows).sort_values("load_pct", ascending=False).reset_index(drop=True)
    ref = ref.rename(columns={"median_dur_h": "median_duration_hours"})
    return ref


def _run_self_check(metrics: pd.DataFrame, n_period_days: int, excluded: list[str]) -> list[str]:
    failures: list[str] = []

    if metrics["oblast"].str.contains("Luhanska", case=False).any():
        failures.append("у DataFrame є Luhanska oblast")
    if not ((metrics["load_pct"] >= 0) & (metrics["load_pct"] <= 100)).all():
        failures.append("load_pct не в межах 0..100")
    if metrics.isna().any().any():
        failures.append("є NaN у DataFrame")
    if not HEATMAP_HTML.exists() or HEATMAP_HTML.stat().st_size == 0:
        failures.append("heatmap.html не створено або порожній")
    else:
        html = HEATMAP_HTML.read_text(encoding="utf-8")
        if "plotly" not in html.lower():
            failures.append("heatmap.html не містить plotly")

    ref = _reference_from_check_axes()
    merged = metrics.merge(ref, on="oblast", suffixes=("_hm", "_ref"))
    for col in ("load_pct", "days_with_alert", "days_with_alert_pct", "activations_per_day"):
        diff = (merged[f"{col}_hm"] - merged[f"{col}_ref"]).abs().max()
        if diff > 1e-6:
            failures.append(f"розбіжність з check_axes для {col}: max diff={diff}")

    med_diff = (
        merged["median_duration_hours_hm"] - merged["median_duration_hours_ref"]
    ).abs().max()
    if med_diff > 1e-6:
        failures.append(f"розбіжність median_duration_hours: max diff={med_diff}")

    if not excluded:
        failures.append("Luhanska не виключена з розрахунку")

    return failures


def main() -> None:
    metrics, n_period_days, excluded = compute_region_metrics()
    fig, chart_type, reason = build_heatmap(metrics, n_period_days)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(HEATMAP_HTML), include_plotlyjs="cdn")

    _print_health_card(metrics, chart_type, reason)
    failures = _run_self_check(metrics, n_period_days, excluded)

    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
