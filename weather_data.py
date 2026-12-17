"""
weather_data.py
---------------
Data layer: downloads daily weather history from Open-Meteo, keeps the city
CSV up to date, builds the features and targets, and splits by date.

Every feature uses only today and earlier days, so nothing leaks from tomorrow.
"""

import os
from datetime import date, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

CITIES = {
    "chennai": (13.0827, 80.2707),
    "trichy": (10.7905, 78.7047),
    "madurai": (9.9252, 78.1198),
}
START_DATE = "2021-01-01"        # first day to download for a new city
SPLIT_DATE = "2026-01-01"        # train before this date, test on/after it
RAIN_MM = 1.0                    # a day with at least 1 mm counts as rain

BASE = ["tmax", "tmin", "precip", "humidity", "pressure", "wind"]
FEATURES = (BASE
            + [f"{c}_lag{l}" for c in BASE for l in (1, 2, 3)]
            + ["tmax_avg7", "pressure_change", "doy_sin", "doy_cos"])

DAILY_VARS = ("temperature_2m_max,temperature_2m_min,precipitation_sum,"
              "relative_humidity_2m_mean,pressure_msl_mean,windspeed_10m_max")
RENAME = {
    "temperature_2m_max (°C)": "tmax",
    "temperature_2m_min (°C)": "tmin",
    "precipitation_sum (mm)": "precip",
    "relative_humidity_2m_mean (%)": "humidity",
    "pressure_msl_mean (hPa)": "pressure",
    "windspeed_10m_max (km/h)": "wind",
}


def city_csv(city):
    return os.path.join(DATASET_DIR, f"{city}_weather.csv")


def read_clean(text):
    """Open-Meteo files have a few metadata lines above the column header; skip them."""
    header = next(i for i, line in enumerate(text.splitlines()) if line.startswith("time,"))
    return pd.read_csv(StringIO(text), skiprows=header)


def update_dataset(city):
    """Append any missing days to the city CSV. Returns a status message."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    path = city_csv(city)
    limit = date.today() - timedelta(days=2)          # the archive lags about 2 days
    old = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = read_clean(f.read())
        start = pd.to_datetime(old["time"]).max().date() + timedelta(days=1)
    else:
        start = date.fromisoformat(START_DATE)
    if start > limit:
        return "Dataset already up to date."

    lat, lon = CITIES[city]
    url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
           f"&start_date={start}&end_date={limit}&daily={DAILY_VARS}"
           f"&timezone=Asia%2FKolkata&format=csv")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    new = read_clean(resp.text)
    combined = new if old is None else pd.concat([old, new])
    combined.drop_duplicates(subset="time", keep="last").to_csv(path, index=False)
    return f"Downloaded {len(new)} new rows ({start} to {limit})."


def load_features(city):
    """Read the city CSV and return one row per day with features and targets."""
    with open(city_csv(city), encoding="utf-8") as f:
        df = read_clean(f.read())
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True).rename(columns=RENAME)

    for c in BASE:
        for l in (1, 2, 3):
            df[f"{c}_lag{l}"] = df[c].shift(l)
    df["tmax_avg7"] = df["tmax"].rolling(7).mean()
    df["pressure_change"] = df["pressure"].diff()
    doy = df["time"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    df["target_tmax_next_day"] = df["tmax"].shift(-1)
    df["rain_tomorrow"] = (df["precip"].shift(-1) >= RAIN_MM).astype(int)
    return df.dropna().reset_index(drop=True)


def split(df, split_date=SPLIT_DATE):
    """Date-based split. Returns (train, test)."""
    return df[df["time"] < split_date], df[df["time"] >= split_date]
