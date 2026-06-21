"""Збірка локального сайту-експлейнера index.html (heatmap-site)."""

from __future__ import annotations

import json
import sys

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL

from src.config import DATA_DIR, LOCAL_TZ, PROJECT_ROOT
from src.data import CLEAN_PATH
from src.features import DAILY_BY_REGION_PATH, DAILY_NATIONAL_PATH
from src.heatmap import build_region_bar_chart, compute_region_metrics

INDEX_HTML = PROJECT_ROOT / "index.html"
FORECAST_METRICS_PATH = DATA_DIR / "forecast_metrics.csv"
TEST_DAYS = 28
SEASONAL_PERIOD = 7
WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def build_lens_a_bar(
    metrics: pd.DataFrame, n_days: int
) -> tuple[list[dict], dict, int]:
    fig = build_region_bar_chart(metrics, n_days)
    fig_dict = json.loads(fig.to_json())
    layout = fig_dict["layout"]
    layout.pop("template", None)
    traces = fig_dict["data"]
    n_regions = len(metrics)
    print(f"\nЛінза А: bar-теплокарта — {n_regions} областей")
    return traces, layout, n_regions


def _load_clean_light() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_PATH, usecols=["oblast", "started", "hour"])
    df["started"] = pd.to_datetime(df["started"], utc=True).dt.tz_convert(LOCAL_TZ)
    if "hour" not in df.columns or df["hour"].isna().any():
        df["hour"] = df["started"].dt.hour
    df["weekday"] = df["started"].dt.weekday
    return df


def _hour_weekday_matrix(clean: pd.DataFrame, oblast: str | None) -> list[list[float]]:
    sub = clean if oblast is None else clean[clean["oblast"] == oblast]
    if oblast is None:
        date_range = pd.date_range(sub["started"].min().normalize(), sub["started"].max().normalize(), freq="D")
    else:
        date_range = pd.date_range(sub["started"].min().normalize(), sub["started"].max().normalize(), freq="D")
    weekday_counts = date_range.to_series().dt.weekday.value_counts().to_dict()
    grouped = sub.groupby(["weekday", "hour"]).size().reset_index(name="total")
    grouped["mean"] = grouped.apply(lambda r: r["total"] / weekday_counts.get(r["weekday"], 1), axis=1)
    pivot = grouped.pivot(index="hour", columns="weekday", values="mean").fillna(0)
    matrix = []
    for h in range(24):
        row = [float(pivot.loc[h, w]) if h in pivot.index and w in pivot.columns else 0.0 for w in range(7)]
        matrix.append(row)
    return matrix


def _trend_series(counts: pd.Series) -> dict:
    s = counts.astype(float)
    return {
        "dates": [d.isoformat() for d in s.index],
        "count": s.tolist(),
        "ma7": s.rolling(7, min_periods=1).mean().tolist(),
        "ma30": s.rolling(30, min_periods=1).mean().tolist(),
        "ma100": s.rolling(100, min_periods=1).mean().tolist(),
    }


def _stl_series(counts: pd.Series) -> dict:
    stl = STL(counts.astype(float), period=7, robust=True).fit()
    idx = [d.isoformat() for d in counts.index]
    return {
        "dates": idx,
        "observed": counts.tolist(),
        "trend": stl.trend.tolist(),
        "seasonal": stl.seasonal.tolist(),
        "resid": stl.resid.tolist(),
    }


def _forecast_series() -> dict:
    df = pd.read_csv(DAILY_NATIONAL_PATH, parse_dates=["date"])
    series = df.set_index("date")["count"].astype(float).sort_index()
    test = series.iloc[-TEST_DAYS:]
    train = series.iloc[:-TEST_DAYS]
    model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=SEASONAL_PERIOD
    ).fit(optimized=True)
    fc = model.forecast(TEST_DAYS)
    sim = model.simulate(TEST_DAYS, anchor="end", repetitions=500, random_state=42)
    metrics = pd.read_csv(FORECAST_METRICS_PATH)
    hw_mase = float(metrics.loc[metrics["model"] == "holt_winters", "MASE"].iloc[0])
    return {
        "train_dates": [d.isoformat() for d in train.iloc[-60:].index],
        "train_vals": train.iloc[-60:].tolist(),
        "test_dates": [d.isoformat() for d in test.index],
        "test_vals": test.tolist(),
        "fc_dates": [d.isoformat() for d in fc.index],
        "fc_vals": fc.tolist(),
        "lower": sim.quantile(0.05, axis=1).tolist(),
        "upper": sim.quantile(0.95, axis=1).tolist(),
        "mase": hw_mase,
        "beat_baseline": hw_mase < 1,
    }


def phase2_lenses(
    bar_traces: list[dict],
    bar_layout: dict,
    metrics: pd.DataFrame,
    n_days: int,
) -> dict:
    clean = _load_clean_light()
    national = pd.read_csv(DAILY_NATIONAL_PATH, parse_dates=["date"]).sort_values("date")
    by_region = pd.read_csv(DAILY_BY_REGION_PATH, parse_dates=["date"]).sort_values("date")
    regions = [c for c in by_region.columns if c != "date"]

    hour_weekday = {"__national__": _hour_weekday_matrix(clean, None)}
    for r in regions:
        hour_weekday[r] = _hour_weekday_matrix(clean, r)

    trend = {"__national__": _trend_series(national.set_index("date")["count"])}
    for r in regions:
        trend[r] = _trend_series(by_region.set_index("date")[r])

    stl = _stl_series(national.set_index("date")["count"])
    forecast = _forecast_series()

    payload = {
        "lensATraces": bar_traces,
        "lensALayout": bar_layout,
        "hour_weekday": hour_weekday,
        "trend": trend,
        "stl": stl,
        "forecast": forecast,
        "regions": regions,
        "n_days": n_days,
        "metrics": metrics.to_dict(orient="records"),
    }
    print("ФАЗА 2: OK — лінзи А (bar), Б (коридор), В (тренд), Г (STL), Д (прогноз)")
    return payload


I18N = {
    "ua": {
        "page_title": "Повітряні тривоги: режим, не небезпека",
        "header_title": "Повітряні тривоги в Україні: науковий експлейнер",
        "header_sub": "Descriptive time-series аналіз обласних спрацювань тривоги",
        "disclaimer": (
            "Чесна рамка: ці візуалізації показують режим оголошених тривог "
            "(alert activations), а не пряму небезпеку обстрілів чи уражень."
        ),
        "lang_btn": "EN",
        "lens_a_title": "Лінза А — Мапа режиму",
        "lens_a_body": (
            "Колір області — середня частка доби, коли тривога була оголошена (load_pct). "
            "Темніший відтінок означає, що більша частина доби проходить під сигналом тривоги. "
            "Це описує режим оголошень, а не інтенсивність ударів."
        ),
        "lens_a_not": "Не показує: фактичні обстріли, втрати, траєкторії чи точність попереджень.",
        "lens_b_title": "Лінза Б — Коридор: коли тривоги",
        "lens_b_body": (
            "Теплокарта година×день тижня: де в «тижневому розкладі» найчастіше "
            "починаються спрацювання тривоги. Перемикач області показує локальний ритм."
        ),
        "lens_b_not": "Не показує: тривалість тривог (лише момент початку) і причину сигналу.",
        "lens_c_title": "Лінза В — Тренд",
        "lens_c_body": (
            "Щоденна кількість спрацювань тривоги та ковзні середні (7/30/100 днів). "
            "Можна порівняти національний ряд і окрему область."
        ),
        "lens_c_not": "Не показує: прогноз майбутнього (окремо в лінзі Д) і не є оцінкою загрози.",
        "lens_d_title": "Лінза Г — Розклад ряду (STL)",
        "lens_d_body": (
            "Декомпозиція національного ряду: тренд (довгострокова зміна), "
            "тижнева сезонність і залишок. Допомагає побачити структуру без ACF/PACF."
        ),
        "lens_d_not": "Не показує: причинність, lead-time до подій і стабільність на майбутньому.",
        "lens_e_title": "Лінза Д — Прогноз базового ритму",
        "lens_e_body": (
            "Hold-out 28 днів: факт проти Holt-Winters і 90% коридору. "
            "MASE порівнює модель із seasonal naive baseline."
        ),
        "lens_e_not": "Не показує: прогноз небезпеки; лише базовий ритм activations.",
        "region_label": "Область:",
        "scope_label": "Ряд:",
        "scope_national": "Національний",
        "scope_region": "Область",
        "footer_source": "Джерело даних:",
        "footer_period": "Період:",
        "footer_repo": "Репозиторій проєкту:",
        "mase_beat": "MASE Holt-Winters = {{mase}} (< 1): baseline seasonal naive побито на hold-out.",
        "mase_fail": (
            "MASE Holt-Winters = {{mase}} (≥ 1): baseline не побито — "
            "чесний результат про межу прогнозованості."
        ),
    },
    "en": {
        "page_title": "Air alerts: alert regime, not direct danger",
        "header_title": "Air alerts in Ukraine: scientific explainer",
        "header_sub": "Descriptive time-series analysis of regional alert activations",
        "disclaimer": (
            "Honest framing: these views show the regime of declared air alerts "
            "(alert activations), not direct shelling risk or impacts."
        ),
        "lang_btn": "UA",
        "lens_a_title": "Lens A — Regime map",
        "lens_a_body": (
            "Region color is the average share of the day under an declared alert (load_pct). "
            "Darker blue means more of the day spent under alert sirens. "
            "This describes announcement regime, not strike intensity."
        ),
        "lens_a_not": "Does not show: actual shelling, casualties, trajectories, or warning accuracy.",
        "lens_b_title": "Lens B — Corridor: when alerts start",
        "lens_b_body": (
            "Hour × weekday heatmap of when alert activations typically begin. "
            "Region selector shows local weekly rhythm."
        ),
        "lens_b_not": "Does not show: alert duration (start times only) or alert cause.",
        "lens_c_title": "Lens C — Trend",
        "lens_c_body": (
            "Daily alert activations with 7/30/100-day moving averages. "
            "Compare national series vs a single region."
        ),
        "lens_c_not": "Does not show: future forecast (see Lens D) and is not a danger score.",
        "lens_d_title": "Lens D — Series decomposition (STL)",
        "lens_d_body": (
            "National series split into trend, weekly seasonality, and remainder — "
            "structure without ACF/PACF diagnostics."
        ),
        "lens_d_not": "Does not show: causality, lead-time to events, or future stability.",
        "lens_e_title": "Lens E — Baseline rhythm forecast",
        "lens_e_body": (
            "28-day hold-out: actual vs Holt-Winters with 90% band. "
            "MASE compares against seasonal naive baseline."
        ),
        "lens_e_not": "Does not show: danger forecast — only baseline activation rhythm.",
        "region_label": "Region:",
        "scope_label": "Series:",
        "scope_national": "National",
        "scope_region": "Region",
        "footer_source": "Data source:",
        "footer_period": "Period:",
        "footer_repo": "Project repository:",
        "mase_beat": "MASE Holt-Winters = {{mase}} (< 1): seasonal naive baseline beaten on hold-out.",
        "mase_fail": (
            "MASE Holt-Winters = {{mase}} (≥ 1): baseline not beaten — "
            "honest limit of predictability."
        ),
    },
}


def phase3_i18n() -> dict:
    print("ФАЗА 3: OK — словник UA/EN для всіх текстів і перемикача")
    return I18N


def phase4_assemble(payload: dict, i18n: dict, meta: dict) -> Path:
    data_json = json.dumps(payload, ensure_ascii=False)
    i18n_json = json.dumps(i18n, ensure_ascii=False)
    meta_json = json.dumps(meta, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{i18n["ua"]["page_title"]}</title>
<script src="https://cdn.plot.ly/plotly-3.6.0.min.js"></script>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 0 auto; padding: 1rem 1.25rem; line-height: 1.5; color: #1a1a1a; }}
  header {{ border-bottom: 2px solid #2563eb; padding-bottom: 1rem; margin-bottom: 2rem; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 .25rem; }}
  .sub {{ color: #555; margin: 0 0 .75rem; }}
  .disclaimer {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: .75rem 1rem; font-size: .95rem; }}
  .lang-row {{ display: flex; justify-content: flex-end; margin-bottom: .5rem; }}
  #lang-btn {{ cursor: pointer; padding: .35rem .75rem; border: 1px solid #2563eb; background: #fff; border-radius: 4px; }}
  section.lens {{ margin-bottom: 2.5rem; padding-bottom: 1.5rem; border-bottom: 1px solid #e5e7eb; }}
  section.lens h2 {{ font-size: 1.25rem; margin-top: 0; }}
  .explain {{ font-size: .95rem; }}
  .not-show {{ color: #6b7280; font-size: .9rem; margin-top: .5rem; }}
  .chart {{ width: 100%; min-height: 420px; }}
  .controls {{ margin: .75rem 0; display: flex; gap: .5rem; align-items: center; flex-wrap: wrap; }}
  select {{ padding: .3rem .5rem; max-width: 100%; }}
  footer {{ font-size: .85rem; color: #555; margin-top: 2rem; }}
  #mase-line {{ font-weight: 600; margin-top: .5rem; }}
</style>
</head>
<body>
<header>
  <div class="lang-row"><button id="lang-btn" type="button"></button></div>
  <h1 data-i18n="header_title"></h1>
  <p class="sub" data-i18n="header_sub"></p>
  <p class="disclaimer" data-i18n="disclaimer"></p>
</header>

<section class="lens" id="lens-a">
  <h2 data-i18n="lens_a_title"></h2>
  <div id="chart-a" class="chart"></div>
  <p class="explain" data-i18n="lens_a_body"></p>
  <p class="not-show"><strong>Що це НЕ показує:</strong> <span data-i18n="lens_a_not"></span></p>
</section>

<section class="lens" id="lens-b">
  <h2 data-i18n="lens_b_title"></h2>
  <div class="controls"><label data-i18n="region_label"></label>
    <select id="sel-b"></select></div>
  <div id="chart-b" class="chart"></div>
  <p class="explain" data-i18n="lens_b_body"></p>
  <p class="not-show"><strong>Що це НЕ показує:</strong> <span data-i18n="lens_b_not"></span></p>
</section>

<section class="lens" id="lens-c">
  <h2 data-i18n="lens_c_title"></h2>
  <div class="controls">
    <label data-i18n="scope_label"></label>
    <select id="sel-c-scope"><option value="national" data-i18n-opt="scope_national"></option><option value="region" data-i18n-opt="scope_region"></option></select>
    <select id="sel-c-region" style="display:none"></select>
  </div>
  <div id="chart-c" class="chart"></div>
  <p class="explain" data-i18n="lens_c_body"></p>
  <p class="not-show"><strong>Що це НЕ показує:</strong> <span data-i18n="lens_c_not"></span></p>
</section>

<section class="lens" id="lens-d">
  <h2 data-i18n="lens_d_title"></h2>
  <div id="chart-d" class="chart"></div>
  <p class="explain" data-i18n="lens_d_body"></p>
  <p class="not-show"><strong>Що це НЕ показує:</strong> <span data-i18n="lens_d_not"></span></p>
</section>

<section class="lens" id="lens-e">
  <h2 data-i18n="lens_e_title"></h2>
  <div id="chart-e" class="chart"></div>
  <p id="mase-line"></p>
  <p class="explain" data-i18n="lens_e_body"></p>
  <p class="not-show"><strong>Що це НЕ показує:</strong> <span data-i18n="lens_e_not"></span></p>
</section>

<footer>
  <p><span data-i18n="footer_source"></span> <a href="{meta["data_url"]}" target="_blank" rel="noopener">Vadimkin air-raid dataset</a></p>
  <p><span data-i18n="footer_period"></span> {meta["period"]}</p>
  <p><span data-i18n="footer_repo"></span> <a href="{meta["repo_url"]}" target="_blank" rel="noopener">{meta["repo_url"]}</a></p>
</footer>

<script>
const PAYLOAD = {data_json};
const I18N = {i18n_json};
const META = {meta_json};
let lang = "ua";

function t(key) {{ return I18N[lang][key] || key; }}

function applyLang() {{
  document.documentElement.lang = lang;
  document.title = t("page_title");
  document.querySelectorAll("[data-i18n]").forEach(el => {{
    el.textContent = t(el.getAttribute("data-i18n"));
  }});
  document.querySelectorAll("[data-i18n-opt]").forEach(el => {{
    el.textContent = t(el.getAttribute("data-i18n-opt"));
  }});
  document.getElementById("lang-btn").textContent = t("lang_btn");
  document.querySelectorAll(".not-show strong").forEach(el => {{
    el.textContent = lang === "ua" ? "Що це НЕ показує:" : "What this does NOT show:";
  }});
  const fc = PAYLOAD.forecast;
  const maseTpl = fc.beat_baseline ? t("mase_beat") : t("mase_fail");
  document.getElementById("mase-line").textContent = maseTpl.replace("{{{{mase}}}}", fc.mase.toFixed(4));
}}

document.getElementById("lang-btn").addEventListener("click", () => {{
  lang = lang === "ua" ? "en" : "ua";
  applyLang();
}});

function drawLensA() {{
  Plotly.newPlot("chart-a", PAYLOAD.lensATraces, PAYLOAD.lensALayout, {{responsive: true}});
}}

function drawHourWeekday(region) {{
  const z = PAYLOAD.hour_weekday[region] || PAYLOAD.hour_weekday["__national__"];
  Plotly.newPlot("chart-b", [{{
    type: "heatmap", z, x: {json.dumps(WEEKDAY_LABELS)}, y: Array.from({{length:24}}, (_,i)=>i),
    colorscale: "YlOrRd", colorbar: {{title: "mean activations"}}
  }}], {{height: 480, margin: {{t: 20}}}}, {{responsive: true}});
}}

function drawTrend(key) {{
  const s = PAYLOAD.trend[key] || PAYLOAD.trend["__national__"];
  Plotly.newPlot("chart-c", [
    {{x: s.dates, y: s.count, mode: "lines", name: "daily", line: {{color: "rgba(0,0,0,.25)", width: 1}}}},
    {{x: s.dates, y: s.ma7, mode: "lines", name: "MA7", line: {{width: 1.5}}}},
    {{x: s.dates, y: s.ma30, mode: "lines", name: "MA30", line: {{width: 1.5}}}},
    {{x: s.dates, y: s.ma100, mode: "lines", name: "MA100", line: {{width: 1.5}}}},
  ], {{height: 420, margin: {{t: 20}}}}, {{responsive: true}});
}}

function drawStl() {{
  const s = PAYLOAD.stl;
  Plotly.newPlot("chart-d", [
    {{x: s.dates, y: s.observed, name: "observed", xaxis: "x", yaxis: "y"}},
    {{x: s.dates, y: s.trend, name: "trend", xaxis: "x2", yaxis: "y2"}},
    {{x: s.dates, y: s.seasonal, name: "seasonal", xaxis: "x3", yaxis: "y3"}},
    {{x: s.dates, y: s.resid, name: "resid", xaxis: "x4", yaxis: "y4"}},
  ], {{
    height: 700,
    grid: {{rows: 4, columns: 1, pattern: "independent"}},
    margin: {{t: 20}}
  }}, {{responsive: true}});
}}

function drawForecast() {{
  const f = PAYLOAD.forecast;
  Plotly.newPlot("chart-e", [
    {{x: f.train_dates, y: f.train_vals, name: "train", line: {{color: "#aaa"}}}},
    {{x: f.test_dates, y: f.test_vals, name: "actual", line: {{color: "#000", width: 2}}}},
    {{x: f.fc_dates, y: f.fc_vals, name: "forecast", line: {{color: "#2563eb", width: 2}}}},
    {{x: f.fc_dates, y: f.upper, mode: "lines", line: {{width: 0}}, showlegend: false}},
    {{x: f.fc_dates, y: f.lower, mode: "lines", fill: "tonexty", fillcolor: "rgba(37,99,235,.15)", line: {{width: 0}}, name: "90% band"}},
  ], {{height: 420, margin: {{t: 20}}}}, {{responsive: true}});
}}

const selB = document.getElementById("sel-b");
PAYLOAD.regions.forEach(r => {{ const o = document.createElement("option"); o.value = r; o.textContent = r; selB.appendChild(o); }});
selB.addEventListener("change", () => drawHourWeekday(selB.value));

const selCScope = document.getElementById("sel-c-scope");
const selCRegion = document.getElementById("sel-c-region");
PAYLOAD.regions.forEach(r => {{ const o = document.createElement("option"); o.value = r; o.textContent = r; selCRegion.appendChild(o); }});
function updateTrend() {{
  if (selCScope.value === "national") {{ selCRegion.style.display = "none"; drawTrend("__national__"); }}
  else {{ selCRegion.style.display = "inline"; drawTrend(selCRegion.value); }}
}}
selCScope.addEventListener("change", updateTrend);
selCRegion.addEventListener("change", updateTrend);

applyLang();
drawLensA();
drawHourWeekday(PAYLOAD.regions[0]);
updateTrend();
drawStl();
drawForecast();
</script>
</body>
</html>"""
    INDEX_HTML.write_text(html, encoding="utf-8")
    size_mb = INDEX_HTML.stat().st_size / (1024 * 1024)
    print(f"ФАЗА 4: OK — index.html ({size_mb:.2f} MB)")
    return INDEX_HTML


def _self_check(
    metrics: pd.DataFrame,
    n_regions: int,
    bar_traces: list[dict],
) -> list[str]:
    failures = []
    if not INDEX_HTML.exists():
        failures.append("index.html відсутній")
    else:
        html = INDEX_HTML.read_text(encoding="utf-8")
        html_lower = html.lower()
        for token in ("geojson", "choropleth", "fitbounds", "ukraine_oblasts", "drawmap"):
            if token in html_lower:
                failures.append(f"index.html містить заборонений токен: {token!r}")

    if metrics["oblast"].str.contains("Luhanska", case=False).any():
        failures.append("Luhanska в metrics")

    trace = bar_traces[0]
    if trace.get("type") != "bar":
        failures.append(f"Лінза А: type={trace.get('type')!r}, очікувано bar")

    n_bars = len(trace.get("y", []))
    if n_bars != 24:
        failures.append(f"bar-областей: {n_bars}, очікувано 24")

    print("\n=== SELF-CHECK: Лінза А (bar) ===")
    print(f"  тип: {trace.get('type')}")
    print(f"  областей на bar: {n_bars}")

    dnipro = metrics.loc[metrics["oblast"] == "Dnipropetrovska oblast", "load_pct"].iloc[0]
    zakarp = metrics.loc[metrics["oblast"] == "Zakarpatska oblast", "load_pct"].iloc[0]
    print(f"  топ: Dnipropetrovska = {dnipro:.1f}%")
    print(f"  дно: Zakarpatska = {zakarp:.1f}%")

    return failures


def _release_self_check() -> list[str]:
    failures: list[str] = []
    html = INDEX_HTML.read_text(encoding="utf-8")
    size_kb = INDEX_HTML.stat().st_size / 1024

    print("\n=== ФІНАЛЬНИЙ SELF-CHECK (реліз) ===")
    print(f"index.html: {INDEX_HTML.resolve()}")
    print(f"розмір: {size_kb:.0f} KB")
    print(f"відкривається: DOCTYPE html присутній = {'<!DOCTYPE html>' in html}")

    lenses = {
        "А (bar)": 'id="lens-a"' in html and 'id="chart-a"' in html,
        "Б (коридор)": 'id="lens-b"' in html and 'id="chart-b"' in html and 'id="sel-b"' in html,
        "В (тренд)": 'id="lens-c"' in html and 'id="chart-c"' in html,
        "Г (STL)": 'id="lens-d"' in html and 'id="chart-d"' in html,
        "Д (прогноз)": 'id="lens-e"' in html and 'id="chart-e"' in html,
    }
    print("5 лінз:")
    for name, ok in lenses.items():
        status = "OK" if ok else "MISSING"
        print(f"  {name}: {status}")
        if not ok:
            failures.append(f"лінза {name} відсутня")

    i18n_checks = {
        "UA/EN перемикач": 'id="lang-btn"' in html and "applyLang()" in html,
        "I18N ua+en": '"ua":' in html and '"en":' in html,
        "data-i18n": 'data-i18n="disclaimer"' in html and 'data-i18n="lens_a_body"' in html,
    }
    print("мова UA/EN:")
    for name, ok in i18n_checks.items():
        print(f"  {name}: {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)

    disclaimer_ok = "режим, не небезпека" in html
    print(f"дисклеймер «режим, не небезпека»: {'OK' if disclaimer_ok else 'FAIL'}")
    if not disclaimer_ok:
        failures.append("дисклеймер відсутній")

    bar_ok = '"type": "bar"' in html or '"type":"bar"' in html
    print(f"Лінза А trace type=bar у payload: {'OK' if bar_ok else 'FAIL'}")
    if not bar_ok:
        failures.append("bar trace не знайдено")

    forbidden = ("geojson", "choropleth", "fitbounds", "ukraine_oblasts", "drawmap", "maptraces")
    found = [t for t in forbidden if t in html.lower()]
    print(f"мапні залишки (geojson/choropleth/map): {'немає' if not found else found}")
    if found:
        failures.append(f"мапні токени: {found}")

    draw_ok = all(
        fn in html
        for fn in ("drawLensA()", "drawHourWeekday(", "drawTrend(", "drawStl()", "drawForecast()")
    )
    print(f"функції малювання 5 лінз: {'OK' if draw_ok else 'FAIL'}")
    if not draw_ok:
        failures.append("не всі draw* функції")

    return failures


def main() -> None:
    metrics, n_days, excluded = compute_region_metrics()
    bar_traces, bar_layout, n_regions = build_lens_a_bar(metrics, n_days)
    payload = phase2_lenses(bar_traces, bar_layout, metrics, n_days)
    i18n = phase3_i18n()

    national = pd.read_csv(DAILY_NATIONAL_PATH, parse_dates=["date"])
    period = f"{national['date'].min().date()} — {national['date'].max().date()}"
    try:
        import subprocess

        repo_url = subprocess.check_output(
            ["git", "remote", "get-url", "origin"], text=True, cwd=PROJECT_ROOT
        ).strip()
    except Exception:
        repo_url = "https://github.com/MikeCrpt/task-21-06-"

    meta = {
        "period": period,
        "data_url": "https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset",
        "repo_url": repo_url,
        "excluded": excluded,
        "matched": n_regions,
    }
    phase4_assemble(payload, i18n, meta)

    failures = _self_check(metrics, n_regions, bar_traces)
    release_failures = _release_self_check()
    failures.extend(release_failures)
    print("\n=== ЗАГАЛЬНА КАРТКА ===")
    print(f"index.html: {INDEX_HTML.resolve()}")
    print(f"Розмір: {INDEX_HTML.stat().st_size / 1024:.0f} KB")
    print(f"Лінза А: bar-теплокарта ({n_regions} областей)")
    print(f"Виключено: {', '.join(excluded)}")
    print()
    if failures:
        print("SELF-CHECK: FAILED")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SELF-CHECK: PASSED")


if __name__ == "__main__":
    main()
