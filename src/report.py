import sys
from pathlib import Path

import matplotlib
import pandas as pd
from fpdf import FPDF

from src.config import DATA_DIR, FIGURES_DIR, PROJECT_ROOT
from src.data import CLEAN_PATH, RAW_PATH
from src.features import DAILY_BY_REGION_PATH, DAILY_NATIONAL_PATH
from src.forecast import METRICS_PATH

REPORT_MD = PROJECT_ROOT / "report.md"
REPORT_PDF = PROJECT_ROOT / "report.pdf"
TIMESERIES_DIAG_PATH = DATA_DIR / "timeseries_diag.csv"
EDA_SUMMARY_PATH = DATA_DIR / "eda_summary.csv"

FIGURE_FILES = [
    FIGURES_DIR / "fig_01_trend.png",
    FIGURES_DIR / "fig_02_heatmap_hour_weekday.png",
    FIGURES_DIR / "fig_03_top_regions.png",
    FIGURES_DIR / "fig_04_monthly.png",
    FIGURES_DIR / "fig_05_stl.png",
    FIGURES_DIR / "fig_06_acf_pacf.png",
    FIGURES_DIR / "fig_07_forecast.png",
]


def _find_unicode_font() -> Path | None:
    candidates = [
        Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/Library/Fonts/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_context() -> dict:
    raw_rows = len(pd.read_csv(RAW_PATH))
    clean = pd.read_csv(CLEAN_PATH)
    clean_rows = len(clean)
    n_regions = clean["oblast"].nunique()

    national = pd.read_csv(DAILY_NATIONAL_PATH, parse_dates=["date"])
    date_min = national["date"].min().strftime("%Y-%m-%d")
    date_max = national["date"].max().strftime("%Y-%m-%d")
    total_activations = int(national["count"].sum())
    max_row = national.loc[national["count"].idxmax()]
    max_day = max_row["date"].strftime("%Y-%m-%d")
    max_count = int(max_row["count"])

    region_daily = pd.read_csv(DAILY_BY_REGION_PATH)
    region_cols = [c for c in region_daily.columns if c != "date"]

    eda = pd.read_csv(EDA_SUMMARY_PATH).iloc[0]
    diag = pd.read_csv(TIMESERIES_DIAG_PATH).iloc[0]
    metrics = pd.read_csv(METRICS_PATH)
    hw = metrics.loc[metrics["model"] == "holt_winters"].iloc[0]
    sn = metrics.loc[metrics["model"] == "seasonal_naive"].iloc[0]

    if hw["MASE"] < 1:
        mase_line = (
            f"MASE Holt-Winters = {hw['MASE']:.4f} (< 1): модель побила seasonal naive baseline."
        )
        verdict = "baseline ПОБИТО"
    else:
        mase_line = (
            f"MASE Holt-Winters = {hw['MASE']:.4f} (≥ 1): модель не побила seasonal naive baseline "
            f"— це чесний валідний результат про межу прогнозованості."
        )
        verdict = "baseline НЕ ПОБИТО"

    return {
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "n_regions": n_regions,
        "date_min": date_min,
        "date_max": date_max,
        "total_activations": total_activations,
        "max_day": max_day,
        "max_count": max_count,
        "region_cols": region_cols,
        "peak_text": eda["peak_text"],
        "adf_stat": float(diag["adf_stat"]),
        "adf_pvalue": float(diag["adf_pvalue"]),
        "adf_conclusion": diag["adf_conclusion"],
        "seasonal_text": diag["seasonal_text"],
        "metrics": metrics,
        "hw": hw,
        "sn": sn,
        "mase_line": mase_line,
        "verdict": verdict,
    }


def _metrics_markdown(metrics: pd.DataFrame) -> str:
    lines = [
        "| model | MAE | RMSE | MAPE | MASE |",
        "|-------|-----|------|------|------|",
    ]
    for _, row in metrics.iterrows():
        lines.append(
            f"| {row['model']} | {row['MAE']:.4f} | {row['RMSE']:.4f} | "
            f"{row['MAPE']:.4f} | {row['MASE']:.4f} |"
        )
    return "\n".join(lines)


def build_report_md(ctx: dict) -> str:
    regions_list = ", ".join(ctx["region_cols"][:8]) + f" … (усього {ctx['n_regions']})"
    metrics_table = _metrics_markdown(ctx["metrics"])

    return f"""# Звіт: descriptive time-series аналіз обласних спрацювань тривоги

## §1. Дані

Джерело: офіційний датасет alert activations (обласні спрацювання тривоги, не «атаки»).

- Сирих записів: **{ctx['raw_rows']:,}**
- Після чистки: **{ctx['clean_rows']:,}**
- Областей: **{ctx['n_regions']}** ({regions_list})
- Діапазон дат (національний ряд): **{ctx['date_min']}** — **{ctx['date_max']}**
- Сумарних щоденних activations (національно): **{ctx['total_activations']:,}**
- Піковий день за activations: **{ctx['max_day']}** ({ctx['max_count']:,} activations)

## §2. EDA

Описова візуалізація щоденного ритму activations (рис. 01–04):

- **fig_01_trend** — тренд і ковзні середні (7/30 днів)
- **fig_02_heatmap_hour_weekday** — середні activations за годиною та днем тижня (Kyiv)
- **fig_03_top_regions** — топ-12 областей за сумарними activations
- **fig_04_monthly** — місячні activations

Пік активності (з `eda_summary.csv`): **{ctx['peak_text']}**.

## §3. Декомпозиція та діагностика

Ряд: щоденна кількість activations (`daily_national.csv`, поле `count`).

**ADF-тест:** statistic = {ctx['adf_stat']:.4f}, p-value = {ctx['adf_pvalue']:.4f}.  
{ctx['adf_conclusion']}

**STL (period=7):** {ctx['seasonal_text']}

Рисунки: **fig_05_stl** (декомпозиція), **fig_06_acf_pacf** (ACF/PACF, lags=40).

## §4. Прогноз

Hold-out: останні 28 днів = тест. Моделі: seasonal naive (baseline) та Holt-Winters
(statsmodels ExponentialSmoothing, seasonal='add', period=7). Без SARIMAX-гріду.

Метрики (з `forecast_metrics.csv`):

{metrics_table}

{ctx['mase_line']}

Рисунок: **fig_07_forecast** — факт тесту, прогноз Holt-Winters і 90% інтервал.

## §5. Lead-time

Не виконувався в кор-версії.

## §6. Межі та інтерпретація

- Аналіз описує **ритм обласних спрацювань тривоги** (alert activations), а не «атаки» чи бойові події.
- Прогнозуємо **кількісний ритм activations**, не причину чи локацію загроз.
- Ряд нестаціонарний; тижнева сезонність слабка — прогнозна цінність обмежена.
- Вердикт hold-out: **{ctx['verdict']}** (MASE = {ctx['hw']['MASE']:.4f}).
- Результати відтворюються одним запуском `python run.py`.
"""


def _pdf_use_unicode() -> tuple[bool, Path | None, str]:
    font_path = _find_unicode_font()
    if font_path is None:
        return False, None, "DejaVuSans не знайдено — PDF англійською, кирилиця може бути зіпсована."
    return True, font_path, ""


def _pdf_add_paragraph(pdf: FPDF, text: str, font_name: str, size: int = 11) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font(font_name, size=size)
    pdf.multi_cell(pdf.epw, 6, text)


def _pdf_add_heading(pdf: FPDF, text: str, font_name: str, size: int = 13) -> None:
    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font(font_name, size=size)
    pdf.multi_cell(pdf.epw, 7, text)
    pdf.set_font(font_name, size=11)


def _pdf_body_sections(pdf: FPDF, ctx: dict, font_name: str, use_unicode: bool) -> None:
    if use_unicode:
        sections = [
            (
                "§1. Дані",
                (
                    f"Сирих записів: {ctx['raw_rows']:,}. Після чистки: {ctx['clean_rows']:,}. "
                    f"Областей: {ctx['n_regions']}. "
                    f"Діапазон: {ctx['date_min']} — {ctx['date_max']}. "
                    f"Піковий день: {ctx['max_day']} ({ctx['max_count']:,} activations). "
                    "Термін: обласні спрацювання тривоги (alert activations), не атаки."
                ),
            ),
            (
                "§2. EDA",
                (
                    f"Пік активності: {ctx['peak_text']}. "
                    "Рис. 01-04: тренд, heatmap година x день, топ-12 областей, місячні activations."
                ),
            ),
            (
                "§3. Декомпозиція",
                (
                    f"ADF p-value = {ctx['adf_pvalue']:.4f}. {ctx['adf_conclusion']} "
                    f"{ctx['seasonal_text']} Рис. 05–06: STL та ACF/PACF."
                ),
            ),
            (
                "§4. Прогноз",
                (
                    f"Hold-out 28 днів. Seasonal naive vs Holt-Winters. "
                    f"{ctx['mase_line']} Вердикт: {ctx['verdict']}. Рис. 07."
                ),
            ),
            (
                "§5. Lead-time",
                "Не виконувався в кор-версії.",
            ),
            (
                "§6. Межі",
                (
                    "Прогнозуємо ритм activations, не атаки чи загрози. "
                    "Ряд нестаціонарний; тижнева сезонність слабка. "
                    "Результат відтворюється через python run.py."
                ),
            ),
        ]
    else:
        sections = []

    for title, body in sections:
        _pdf_add_heading(pdf, title, font_name)
        _pdf_add_paragraph(pdf, body, font_name)


def build_report_pdf(ctx: dict, md_text: str) -> tuple[Path, bool, str]:
    use_unicode, font_path, font_warning = _pdf_use_unicode()
    font_name = "DejaVu" if use_unicode else "Helvetica"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    if use_unicode and font_path is not None:
        pdf.add_font("DejaVu", "", str(font_path))
        pdf.set_font("DejaVu", size=11)
    else:
        pdf.set_font("Helvetica", size=11)

    pdf.add_page()
    title = (
        "Звіт: descriptive time-series аналіз alert activations"
        if use_unicode
        else "Report: air alerts time-series (English fallback)"
    )
    pdf.set_x(pdf.l_margin)
    pdf.set_font(font_name, size=16)
    pdf.multi_cell(pdf.epw, 10, title)
    pdf.ln(2)

    if use_unicode:
        _pdf_body_sections(pdf, ctx, font_name, use_unicode=True)
    else:
        _pdf_add_paragraph(pdf, _english_fallback_body(ctx), font_name)

    pdf.add_page()
    pdf.set_font(font_name, size=12)
    hdr = "Таблиця метрик прогнозу" if use_unicode else "Forecast metrics"
    pdf.cell(0, 8, hdr, ln=True)
    pdf.set_font(font_name, size=10)
    cols = ["model", "MAE", "RMSE", "MAPE", "MASE"]
    col_w = 38
    for col in cols:
        pdf.cell(col_w, 7, col, border=1)
    pdf.ln()
    for _, row in ctx["metrics"].iterrows():
        for col in cols:
            val = f"{row[col]:.4f}" if col != "model" else str(row[col])
            pdf.cell(col_w, 7, val, border=1)
        pdf.ln()

    captions_uk = [
        "fig_01: тренд activations",
        "fig_02: heatmap година x день тижня",
        "fig_03: топ-12 областей",
        "fig_04: місячні activations",
        "fig_05: STL декомпозиція",
        "fig_06: ACF / PACF",
        "fig_07: прогноз hold-out",
    ]
    captions_en = [
        "fig_01: activations trend",
        "fig_02: hour x weekday heatmap",
        "fig_03: top-12 regions",
        "fig_04: monthly activations",
        "fig_05: STL decomposition",
        "fig_06: ACF / PACF",
        "fig_07: hold-out forecast",
    ]
    captions = captions_uk if use_unicode else captions_en

    for fig_path, caption in zip(FIGURE_FILES, captions, strict=True):
        pdf.add_page()
        pdf.set_font(font_name, size=11)
        pdf.cell(0, 8, caption, ln=True)
        pdf.image(str(fig_path), w=190)

    pdf.output(str(REPORT_PDF))
    return REPORT_PDF, use_unicode, font_warning


def _english_fallback_body(ctx: dict) -> str:
    return f"""## 1. Data
Raw rows: {ctx['raw_rows']}. Clean rows: {ctx['clean_rows']}. Regions: {ctx['n_regions']}.
Date range: {ctx['date_min']} - {ctx['date_max']}.

## 2. EDA
Peak activity: {ctx['peak_text']}. See fig_01-04.

## 3. Decomposition
ADF p-value: {ctx['adf_pvalue']:.4f}. {ctx['seasonal_text']}

## 4. Forecast
MASE Holt-Winters: {ctx['hw']['MASE']:.4f}. Verdict: {ctx['verdict']}.

## 5. Lead-time
Not performed in core version.

## 6. Limits
We forecast alert activation rhythm, not attacks.
"""


def _print_health_card(ctx: dict, use_unicode: bool, font_warning: str) -> None:
    print("\n=== КАРТКА ЗДОРОВ'Я (звіт) ===")
    print(f"report.md:  {REPORT_MD.resolve()}")
    print(f"report.pdf: {REPORT_PDF.resolve()} ({REPORT_PDF.stat().st_size / 1024:.0f} KB)")
    print(f"PDF Unicode: {'так (DejaVuSans)' if use_unicode else 'ні — fallback EN'}")
    if font_warning:
        print(f"⚠ {font_warning}")
    print(f"фігур у PDF: {len(FIGURE_FILES)}")
    print(f"MASE рядок: {ctx['mase_line']}")


def _run_self_check(use_unicode: bool) -> list[str]:
    failures: list[str] = []
    if not REPORT_MD.exists():
        failures.append("report.md відсутній")
    if not REPORT_PDF.exists() or REPORT_PDF.stat().st_size == 0:
        failures.append("report.pdf відсутній або порожній")
    for fig in FIGURE_FILES:
        if not fig.exists():
            failures.append(f"відсутня {fig.name}")
    if use_unicode:
        sample = REPORT_PDF.read_bytes()
        md_text = REPORT_MD.read_text(encoding="utf-8")
        if "тривог" not in md_text and "спрацюван" not in md_text:
            failures.append("report.md без кирилиці")
        if b"\x00DejaVu" not in sample and b"/Font" not in sample:
            failures.append("PDF без вбудованого шрифту")
    return failures


def main() -> None:
    ctx = _load_context()
    md_text = build_report_md(ctx)
    REPORT_MD.write_text(md_text, encoding="utf-8")
    _, use_unicode, font_warning = build_report_pdf(ctx, md_text)
    _print_health_card(ctx, use_unicode, font_warning)
    failures = _run_self_check(use_unicode)

    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
