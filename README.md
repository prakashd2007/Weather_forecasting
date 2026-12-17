# 🌦️ Comparative Study of Regression and Classification Models for Next-Day Weather Prediction

A beginner-friendly machine learning project. It predicts **tomorrow's highest temperature** (a number) and
**whether it will rain tomorrow** (yes or no) for Indian cities, using real daily weather history from
Open-Meteo. Every model is compared against a simple "same as today" benchmark.

> ⚠️ **Educational disclaimer:** Predictions are statistical estimates from one city's history. They are not
> an official forecast and should not be used for safety or business decisions.

---

## 1. Project at a Glance

| Item | Details |
|---|---|
| **Goal** | Predict next-day maximum temperature and rain, and compare the models honestly on unseen data |
| **Data** | Open-Meteo daily archive, 2021 to the present, for Chennai, Trichy and Madurai |
| **Target 1 (regression)** | `target_tmax_next_day`: tomorrow's maximum temperature (°C) |
| **Target 2 (classification)** | `rain_tomorrow`: 1 if tomorrow's rainfall is at least 1 mm |
| **Split** | Date-based: train before 2026-01-01, test from 2026-01-01 (never random) |
| **Dashboard** | Streamlit app in `app.py` |

### Models and their jobs

| Model | Task | Output | How it is judged |
|---|---|---|---|
| Today's value (benchmark) | Both | Tomorrow = today | Same metrics as the models |
| Linear Regression | Regression | Tomorrow's max temperature | MAE, RMSE |
| KNN regression (k = 10) | Regression | Tomorrow's max temperature | MAE, RMSE |
| Naive Bayes (log rainfall) | Classification | Rain / no rain | Accuracy, precision, recall, F1 |
| Logistic Regression (balanced) | Classification | Rain / no rain | Accuracy, precision, recall, F1 |

---

## 2. Project Structure

```text
Weather_forecasting/
├── dataset/                          # city CSVs (created and updated automatically)
│   ├── chennai_weather.csv
│   ├── trichy_weather.csv
│   └── madurai_weather.csv
├── outputs/                          # charts, result tables, report and slides
├── weather_data.py                   # download, update, features, date split
├── temperature_models.py             # Linear Regression, KNN, benchmark (temperature)
├── rain_models.py                    # Naive Bayes, Logistic Regression, benchmark (rain)
├── plots.py                          # chart builders (used by the scripts and the dashboard)
├── model_comparison.py               # main entry point: runs everything and saves outputs
├── app.py                            # Streamlit dashboard
├── make_outputs.py                   # builds the report PDF and the slides
├── requirements.txt
└── README.md
```

### What each file does

| File | Beginner-friendly explanation |
|---|---|
| `weather_data.py` | The data kitchen. Downloads missing days, reads the CSV, creates the lag and season features, and splits by date. |
| `temperature_models.py` | Trains the temperature models on the training period and scores them on the test period. |
| `rain_models.py` | Trains the rain classifiers and scores them with accuracy, precision, recall and F1. |
| `plots.py` | Draws the three charts. Each function returns a figure, so it can be saved or shown in the dashboard. |
| `model_comparison.py` | Runs the full comparison for one city and writes the charts and CSV tables to `outputs/`. |
| `app.py` | Interactive dashboard: pick a city, a split date and a rain threshold. |
| `make_outputs.py` | Builds the report and presentation. Tables and numbers come from the current run. |

---

## 3. Installation (Windows PowerShell / CMD)

```powershell
cd "D:\T4T AI Internship\Project\Weather_forecasting"
python -m pip install -r requirements.txt
```

Check the install:

```powershell
python -c "import pandas, sklearn, matplotlib, streamlit; print('OK')"
```

---

## 4. How to Run

### 4.1 Run the full comparison (one command)

```powershell
python model_comparison.py
```

This downloads any new weather days for Trichy, prints the results tables, and saves the charts and CSVs
to `outputs/`. The first run for a new city downloads the full history from 2021, which takes about a minute.

Options:

```powershell
python model_comparison.py --city chennai
python model_comparison.py --city madurai --split-date 2025-01-01
python model_comparison.py --no-download          # use the saved CSV only
python model_comparison.py --threshold 0.4        # Naive Bayes rain threshold
```

### 4.2 Open the dashboard

```powershell
streamlit run app.py
```

Then open http://localhost:8501. Use **Download latest weather data** in the sidebar to add new days.

### 4.3 Build the report and slides

```powershell
python make_outputs.py
```

This creates `outputs/<city>_weather_report.pdf` and `outputs/<city>_weather_presentation.pptx`.

---

## 5. Data Preparation and Leakage Prevention

| Step | What happens |
|---|---|
| Download | Open-Meteo archive API. Missing days are appended to `dataset/<city>_weather.csv`. |
| Lag features | Yesterday, two days ago and three days ago, for each daily variable. |
| Trend features | 7-day average temperature and the one-day pressure change. |
| Season features | Sine and cosine of the day of year, so late December and early January are close. |
| Targets | Tomorrow's maximum temperature and tomorrow's rain flag, built with `shift(-1)`. |
| Split | Rows before the split date train the models; rows on or after it test them. |

**Why no leakage?** Every feature uses today or earlier days. The targets are the only values that look
forward, and they are never used as inputs.

**Why log rainfall for Naive Bayes?** Most days have little or no rain, so the values are heavily skewed.
A log transform makes them closer to the bell shape that Naive Bayes assumes.

**Why balanced weights for Logistic Regression?** Rainy days are less common than dry days. Balanced
weights stop the model from favouring "no rain".

**Why scaling for KNN?** Pressure is around 1000 while precipitation is often 0. Without scaling,
pressure would dominate the distance calculation.

---

## 6. Results

Results change with the city, the split date and the threshold. Run `python model_comparison.py` to
produce the tables for your settings. They are saved as CSV files in `outputs/`:

- `<city>_temperature_results.csv`
- `<city>_rain_results.csv`
- `<city>_linear_regression_coefficients.csv`

Charts saved to `outputs/`:

| Chart | What it shows |
|---|---|
| `<city>_temperature_error.png` | Average temperature mistake per method (shorter is better) |
| `<city>_temperature_days.png` | Real temperature and each guess for the first 30 test days |
| `<city>_rain_comparison.png` | Rain scores for each model as percentages (taller is better) |

---

## 7. Limitations and Responsible Use

- **One city and one test period.** Results may not hold for other cities or years.
- **Settings were chosen by looking at results.** For a fair report, pick k and the threshold on an earlier
  validation period, then test once. Use `--split-date` to try this.
- **A simple benchmark is strong.** Daily temperature changes slowly, so "same as today" is hard to beat.
- **Not a forecast service.** Professional forecasts use far more data and physical models.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `python -m pip install -r requirements.txt` in this folder. |
| `Download skipped` message | No internet or the API is busy. The script uses the saved CSV. Run again later. |
| Results do not change after downloading | Check that the last date in `dataset/<city>_weather.csv` moved forward. |
| Charts missing from `outputs/` | Run `python model_comparison.py` first; `make_outputs.py` needs the charts. |
