"""
make_outputs.py
---------------
Builds the report (PDF) and the presentation (PPTX) from the current results.
Every table and number is read from the model results, so the documents
always match the latest run.

Run after model_comparison.py (or let this script run the comparison itself):
    python make_outputs.py
    python make_outputs.py --city chennai --split-date 2025-01-01
"""

import argparse
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from pptx import Presentation
from pptx.util import Inches, Pt

from model_comparison import run_all, save_outputs
from weather_data import CITIES, OUTPUT_DIR, SPLIT_DATE


def df_to_rows(df, fmt):
    header = list(df.columns)
    body = [[fmt(c, v) for c, v in zip(df.columns, row)] for row in df.itertuples(index=False)]
    return [header] + body


def fmt_value(col, v):
    if isinstance(v, str):
        return v
    return f"{v:.3f}" if col in ("Accuracy", "Precision", "Recall", "F1") else f"{v:.2f}"


def build_report(res, pdf_path, figs):
    city = res["city"].capitalize()
    temp, rain = res["temp"]["table"], res["rain"]["table"]
    best_temp = temp.sort_values("MAE (°C)").iloc[0]
    best_rain = rain.sort_values("F1", ascending=False).iloc[0]
    baseline_rain = rain[rain["Model"].str.startswith("Today")].iloc[0]
    baseline_temp = temp[temp["Model"].str.startswith("Today")].iloc[0]

    styles = getSampleStyleSheet()
    H1, H2, BODY, CAPTION = styles["Heading1"], styles["Heading2"], styles["BodyText"], styles["Italic"]

    def table(rows):
        t = Table(rows, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        return t

    def figure(path, caption):
        w, h = ImageReader(path).getSize()
        return [Image(path, width=16 * cm, height=16 * cm * h / w),
                Paragraph(caption, CAPTION), Spacer(1, 0.4 * cm)]

    p = lambda text, style=BODY: Paragraph(text, style)
    s = [p(f"Comparative Study of Regression and Classification Models for Next-Day Weather "
           f"Prediction: {city}", styles["Title"]), Spacer(1, 0.5 * cm),
         p("1. Introduction", H1),
         p("Short-term weather forecasts support farming, transport and daily planning. This study asks two "
           "questions: how accurately can tomorrow's highest temperature be predicted from today's weather, "
           "and can we predict whether it will rain tomorrow? Both are answered for " + city + " with simple, "
           "widely used machine learning methods."),
         p("2. Data", H1),
         p("The data is the Open-Meteo historical archive: free daily records for any location. The daily "
           "variables are maximum and minimum temperature, rainfall, relative humidity, sea-level pressure and "
           f"maximum wind speed. The data is split by date. Models train on data before {SPLIT_DATE} and are "
           f"tested on {res['split_date']} onward ({res['test_days']} test days), so they never see the test "
           "days during training."),
         p("3. Features and why they were chosen", H1),
         p("<b>Lag features</b> (yesterday, two days ago, three days ago): weather changes gradually, so recent "
           "values carry information about tomorrow."),
         p("<b>7-day average temperature</b>: smooths out single-day noise."),
         p("<b>Pressure change</b>: falling pressure often comes before rain or cooler weather."),
         p("<b>Season</b> (sine and cosine of the day of year): lets late December and early January sit close "
           "together, which a plain day number cannot do."),
         p("4. Methods", H1),
         p("<b>Today's value (benchmark).</b> Tomorrow's maximum equals today's; rain tomorrow equals rain today. "
           "Any model should beat this."),
         p("<b>Linear Regression.</b> A weighted sum of the features; simple, and its weights can be inspected."),
         p("<b>K-Nearest Neighbours (k=10).</b> Averages the outcome of the 10 most similar past days; flexible "
           "but sensitive to irrelevant features."),
         p("<b>Naive Bayes.</b> Classifies rain using probabilities. It assumes features are independent and "
           "bell-shaped, which skewed rainfall data is not."),
         p("<b>Logistic Regression with balanced class weights.</b> Classifies rain while giving rainy days "
           "equal weight, which helps when rain is less common."),
         p("<b>Metrics.</b> Temperature: MAE (average error in degrees) and RMSE (penalises large misses more). "
           "Rain: accuracy (share of days correct), precision (share of rain forecasts that were right), recall "
           "(share of rainy days caught), and F1 (a balance of precision and recall)."),
         p("5. Results", H1),
         p("Temperature (next-day maximum)", H2),
         table(df_to_rows(temp, fmt_value)), Spacer(1, 0.3 * cm),
         p(f"{best_temp['Model']} has the lowest average error (MAE {best_temp['MAE (°C)']:.2f} °C). "
           f"The simple guess scores {baseline_temp['MAE (°C)']:.2f} °C, so the gaps are small, which is typical "
           "for daily temperature."),
         Spacer(1, 0.3 * cm),
         p("Rain tomorrow", H2),
         table(df_to_rows(rain, fmt_value)), Spacer(1, 0.3 * cm),
         p(f"{best_rain['Model']} has the highest F1 ({best_rain['F1']:.3f}), with recall {best_rain['Recall']:.2f}. "
           f"The simple guess has F1 {baseline_rain['F1']:.3f} and recall {baseline_rain['Recall']:.2f}."),
         PageBreak(), p("6. Figures", H1)]
    s += figure(figs[0], "Figure 1. Average temperature error per method. Shorter bars are better.")
    s += figure(figs[1], "Figure 2. Real temperature and each model's guess for the first 30 test days.")
    s += figure(figs[2], "Figure 3. Rain prediction scores for each method. Taller bars are better.")
    s += [p("7. Discussion", H1),
          p("Temperature is hard to beat beyond today's value because it changes slowly from day to day. "
            "Rain is different: rainy days cluster, and the added features capture some of that pattern. "
            "Naive Bayes assumes independent, bell-shaped features, which rainfall is not."),
          p("8. Limitations", H1),
          p(f"The study covers one city and one test period. Settings such as k and the rain threshold were "
            "chosen by looking at the results, so the gains are somewhat optimistic. A fair check is to repeat "
            "the study with an earlier validation period and to test other cities."),
          p("9. Conclusion", H1),
          p(f"For temperature, {best_temp['Model']} is the most accurate in this test. For rain, "
            f"{best_rain['Model']} is the strongest by F1. Future work could add weather-forecast model output "
            "as an input and test more cities and years.")]

    doc = SimpleDocTemplate(pdf_path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    doc.build(s)


def bullets_slide(prs, title, bullets):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    tf = slide.placeholders[1].text_frame
    tf.text = bullets[0]
    for b in bullets[1:]:
        tf.add_paragraph().text = b
    for para in tf.paragraphs:
        para.font.size = Pt(20)


def picture_slide(prs, title, path, caption):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    slide.shapes.add_picture(path, Inches(0.7), Inches(1.5), width=Inches(8.6))
    tb = slide.shapes.add_textbox(Inches(0.7), Inches(6.8), Inches(8.6), Inches(0.5))
    tb.text_frame.text = caption
    tb.text_frame.paragraphs[0].font.size = Pt(14)


def build_presentation(res, pptx_path, figs):
    city = res["city"].capitalize()
    temp, rain = res["temp"]["table"], res["rain"]["table"]
    best_temp = temp.sort_values("MAE (°C)").iloc[0]
    best_rain = rain.sort_values("F1", ascending=False).iloc[0]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(10), Inches(7.5)
    bullets_slide(prs, f"Predicting Tomorrow's Weather in {city}",
                  ["Comparing regression and classification models",
                   "Data: Open-Meteo daily history"])
    bullets_slide(prs, "The Problem", ["How hot will tomorrow's peak be?", "Will it rain tomorrow?"])
    bullets_slide(prs, "The Data", ["Daily max and min temperature, rainfall, humidity, pressure, wind",
                                    f"Train before {SPLIT_DATE}, test from {res['split_date']}",
                                    f"{res['test_days']} test days"])
    bullets_slide(prs, "Features We Built", ["Yesterday and the two days before",
                                             "7-day average temperature",
                                             "Pressure change: falling pressure often means rain",
                                             "Season, so December and January sit close together"])
    bullets_slide(prs, "The Models", ["Today's value: the benchmark",
                                      "Linear Regression: weighted sum of features",
                                      "KNN: average of the 10 most similar past days",
                                      "Naive Bayes: probability-based rain classifier",
                                      "Logistic Regression: rain classifier with balanced weights"])
    bullets_slide(prs, "How We Judge Them", ["MAE: average temperature error in degrees",
                                             "Accuracy: share of days predicted correctly",
                                             "Recall: share of rainy days caught",
                                             "F1: balance of precision and recall"])
    picture_slide(prs, "Temperature: Average Error", figs[0],
                  f"Shorter bar = better. {best_temp['Model']} has the lowest error.")
    picture_slide(prs, "Temperature: Real vs Guessed", figs[1],
                  "Dashed lines closer to the black line are better guesses.")
    picture_slide(prs, "Rain: Model Comparison", figs[2],
                  f"{best_rain['Model']} has the highest F1 ({best_rain['F1']:.2f}).")
    bullets_slide(prs, "Key Takeaways", [
        "Temperature is hard to beat: today's value is a strong guess",
        f"Best temperature model here: {best_temp['Model']}",
        f"Best rain model here (F1): {best_rain['Model']}",
        "One city and one test period, so treat the results as a starting point"])
    bullets_slide(prs, "Thank You", ["Questions?"])
    prs.save(pptx_path)


def main():
    parser = argparse.ArgumentParser(description="Build the report PDF and slides")
    parser.add_argument("--city", default="trichy", choices=list(CITIES))
    parser.add_argument("--split-date", default=SPLIT_DATE)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    res = run_all(args.city, args.split_date, args.threshold, download=not args.no_download)
    save_outputs(res)
    stem = os.path.join(OUTPUT_DIR, args.city)
    figs = [f"{stem}_temperature_error.png", f"{stem}_temperature_days.png", f"{stem}_rain_comparison.png"]

    pdf_path = f"{stem}_weather_report.pdf"
    pptx_path = f"{stem}_weather_presentation.pptx"
    build_report(res, pdf_path, figs)
    build_presentation(res, pptx_path, figs)
    print(f"Created:\n  {pdf_path}\n  {pptx_path}")


if __name__ == "__main__":
    main()
