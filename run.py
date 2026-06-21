from src.data import main as data_main
from src.eda import main as eda_main
from src.features import main as features_main
from src.forecast import main as forecast_main
from src.report import main as report_main
from src.timeseries import main as timeseries_main

STAGES = [
    ("data", data_main),
    ("features", features_main),
    ("eda", eda_main),
    ("timeseries", timeseries_main),
    ("forecast", forecast_main),
    ("report", report_main),
]


def main():
    for name, stage_fn in STAGES:
        print(f"\n{'=' * 40}\nSTAGE: {name}\n{'=' * 40}")
        stage_fn()
    print("\nDONE: report.md + report.pdf")


if __name__ == "__main__":
    main()
