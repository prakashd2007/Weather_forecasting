"""
plots.py
--------
Chart builders. Each function returns a matplotlib figure, so the same code
can be saved as a PNG (model_comparison.py) or shown in the dashboard (app.py).
"""

import matplotlib.pyplot as plt
import numpy as np

TEMP_COLORS = ["tab:gray", "tab:blue", "tab:orange"]
RAIN_COLORS = ["tab:blue", "tab:green", "tab:gray"]
RAIN_MEASURES = [("Accuracy", "Overall\ncorrect"),
                 ("Precision", "Rain forecasts\nthat were right"),
                 ("Recall", "Rainy days\ncaught"),
                 ("F1", "Overall score\n(F1)")]


def temperature_error_chart(temp_table, city):
    """Bar chart: average temperature mistake per method (shorter is better)."""
    names = temp_table["Model"].tolist()
    errors = temp_table["MAE (°C)"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(names, errors, color=TEMP_COLORS[:len(names)])
    ax.bar_label(bars, labels=[f"{e:.2f} °C" for e in errors], padding=4, fontsize=12)
    ax.set_title(f"{city.capitalize()}: How Far Off Is Each Method?", fontsize=15)
    ax.set_ylabel("Average mistake (°C)", fontsize=12)
    ax.set_ylim(0, errors.max() * 1.25)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, 0.01, "Shorter bar = better guess of tomorrow's highest temperature",
             ha="center", fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def temperature_days_chart(dates, y_true, preds, city, n=30):
    """Line chart: real temperature vs each guess for the first n test days."""
    fig, ax = plt.subplots(figsize=(12, 6))
    days = dates[:n]
    ax.plot(days, y_true[:n], color="black", linewidth=3, marker="o", label="Real temperature")
    styles = {"Linear Regression": ("tab:blue", "Linear Regression guess"),
              "KNN (k=10)": ("tab:orange", "KNN guess")}
    for key, (color, label) in styles.items():
        if key in preds:
            ax.plot(days, preds[key][:n], color=color, linewidth=2, linestyle="--", label=label)
    ax.set_title(f"{city.capitalize()}: Real vs Guessed Temperature (first {n} test days)", fontsize=15)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Highest temperature (°C)", fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    fig.text(0.5, 0.01, "The closer a dashed line is to the black line, the better the guess",
             ha="center", fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def rain_comparison_chart(rain_table, city, split_date):
    """Grouped bar chart: each rain model's scores as percentages."""
    x = np.arange(len(RAIN_MEASURES))
    models = rain_table["Model"].tolist()
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, model in enumerate(models):
        row = rain_table[rain_table["Model"] == model].iloc[0]
        values = [row[m] * 100 for m, _ in RAIN_MEASURES]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, values, width,
                      label=model, color=RAIN_COLORS[i % len(RAIN_COLORS)])
        ax.bar_label(bars, labels=[f"{b.get_height():.0f}%" for b in bars], padding=3, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in RAIN_MEASURES], fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(f"{city.capitalize()}: Predicting Rain Tomorrow (test from {split_date})", fontsize=15)
    ax.legend(fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, 0.01, "Taller bar = better. 'Rainy days caught' shows how many rainy days the method noticed",
             ha="center", fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)
