"""
model_comparison.py
-------------------
The entry point. Updates the city data, trains every model on the same
training period, scores them on the same test period, saves the charts and
results tables, and prints a summary.

Run:
    python model_comparison.py                       # Trichy, default settings
    python model_comparison.py --city chennai
    python model_comparison.py --split-date 2025-01-01 --no-download
"""

import argparse
import os

from plots import rain_comparison_chart, save, temperature_days_chart, temperature_error_chart
from rain_models import run_rain
from temperature_models import run_temperature
from weather_data import (CITIES, OUTPUT_DIR, SPLIT_DATE, load_features,
                          split, update_dataset)


def run_all(city="trichy", split_date=SPLIT_DATE, threshold=0.5, download=True):
    """Run the full experiment and return all results (no files written)."""
    if download:
        try:
            status = update_dataset(city)
        except Exception as e:                      # offline or API problem: use the saved file
            status = f"Download skipped ({e}). Using the saved file."
        print(status)

    df = load_features(city)
    train, test = split(df, split_date)
    print(f"Loaded {len(df)} rows from {df['time'].min().date()} to {df['time'].max().date()}")
    print(f"Train: {len(train)} days | Test: {len(test)} days (from {split_date})")

    temp = run_temperature(train, test)
    rain = run_rain(train, test, threshold)
    return {"city": city, "split_date": split_date, "threshold": threshold,
            "temp": temp, "rain": rain, "test_days": len(test)}


def save_outputs(res):
    """Write the charts and the results tables to the outputs folder."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    city, temp, rain = res["city"], res["temp"], res["rain"]
    stem = os.path.join(OUTPUT_DIR, city)
    save(temperature_error_chart(temp["table"], city), f"{stem}_temperature_error.png")
    save(temperature_days_chart(temp["dates"], temp["y_true"], temp["preds"], city),
         f"{stem}_temperature_days.png")
    save(rain_comparison_chart(rain["table"], city, res["split_date"]), f"{stem}_rain_comparison.png")
    temp["table"].to_csv(f"{stem}_temperature_results.csv", index=False)
    rain["table"].to_csv(f"{stem}_rain_results.csv", index=False)
    temp["coefs"].to_csv(f"{stem}_linear_regression_coefficients.csv")
    return OUTPUT_DIR


def print_results(res):
    temp, rain = res["temp"], res["rain"]
    print(f"\n=== Temperature: next-day max (test from {res['split_date']}) ===")
    print(temp["table"].to_string(index=False, float_format="%.2f"))
    print("\nLinear Regression coefficients:")
    print(temp["coefs"].to_string(float_format="%+.3f"))
    print(f"\n=== Rain tomorrow (test from {res['split_date']}, NB threshold={res['threshold']}) ===")
    print(rain["table"].to_string(index=False, float_format="%.3f"))


def main():
    parser = argparse.ArgumentParser(description="Weather forecasting model comparison")
    parser.add_argument("--city", default="trichy", choices=list(CITIES))
    parser.add_argument("--split-date", default=SPLIT_DATE, help="test period starts on this date")
    parser.add_argument("--threshold", type=float, default=0.5, help="Naive Bayes rain threshold")
    parser.add_argument("--no-download", action="store_true", help="use the saved CSV only")
    args = parser.parse_args()

    res = run_all(args.city, args.split_date, args.threshold, download=not args.no_download)
    print_results(res)
    folder = save_outputs(res)
    print(f"\nDone. Charts and tables saved in {folder}")


if __name__ == "__main__":
    main()
