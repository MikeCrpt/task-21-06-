# Звіт: descriptive time-series аналіз обласних спрацювань тривоги

## §1. Дані

Джерело: офіційний датасет alert activations (обласні спрацювання тривоги, не «атаки»).

- Сирих записів: **271,894**
- Після чистки: **158,047**
- Областей: **25** (Cherkaska oblast, Chernihivska oblast, Chernivetska oblast, Dnipropetrovska oblast, Donetska oblast, Ivano-Frankivska oblast, Kharkivska oblast, Khersonska oblast … (усього 25))
- Діапазон дат (національний ряд): **2022-03-15** — **2026-06-21**
- Сумарних щоденних activations (національно): **158,047**
- Піковий день за activations: **2026-03-30** (787 activations)

## §2. EDA

Описова візуалізація щоденного ритму activations (рис. 01–04):

- **fig_01_trend** — тренд і ковзні середні (7/30 днів)
- **fig_02_heatmap_hour_weekday** — середні activations за годиною та днем тижня (Kyiv)
- **fig_03_top_regions** — топ-12 областей за сумарними activations
- **fig_04_monthly** — місячні activations

Пік активності (з `eda_summary.csv`): **п'ятниця о 21:00**.

## §3. Декомпозиція та діагностика

Ряд: щоденна кількість activations (`daily_national.csv`, поле `count`).

**ADF-тест:** statistic = 0.1192, p-value = 0.9673.  
ADF p=0.9673 >= 0.05: ряд нестаціонарний (є тренд або структурні зміни; одиничний корінь не відхилено).

**STL (period=7):** Тижнева сезонність (STL, period=7): слабка. Індекс сили сезонності = 0.15 (0=немає, 1=повна); амплітуда сезонної складової ≈ ±24.6 activations/день.

Рисунки: **fig_05_stl** (декомпозиція), **fig_06_acf_pacf** (ACF/PACF, lags=40).

## §4. Прогноз

Hold-out: останні 28 днів = тест. Моделі: seasonal naive (baseline) та Holt-Winters
(statsmodels ExponentialSmoothing, seasonal='add', period=7). Без SARIMAX-гріду.

Метрики (з `forecast_metrics.csv`):

| model | MAE | RMSE | MAPE | MASE |
|-------|-----|------|------|------|
| seasonal_naive | 84.1429 | 111.7484 | 26.5910 | 1.0000 |
| holt_winters | 58.5558 | 78.0818 | 19.9194 | 0.6959 |

MASE Holt-Winters = 0.6959 (< 1): модель побила seasonal naive baseline.

Рисунок: **fig_07_forecast** — факт тесту, прогноз Holt-Winters і 90% інтервал.

## §5. Lead-time

Не виконувався в кор-версії.

## §6. Межі та інтерпретація

- Аналіз описує **ритм обласних спрацювань тривоги** (alert activations), а не «атаки» чи бойові події.
- Прогнозуємо **кількісний ритм activations**, не причину чи локацію загроз.
- Ряд нестаціонарний; тижнева сезонність слабка — прогнозна цінність обмежена.
- Вердикт hold-out: **baseline ПОБИТО** (MASE = 0.6959).
- Результати відтворюються одним запуском `python run.py`.
