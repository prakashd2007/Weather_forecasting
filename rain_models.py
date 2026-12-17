"""
rain_models.py
--------------
Predicts whether it will rain tomorrow (yes/no) with:
  * Naive Bayes           - probability-based, log-transformed rainfall
  * Logistic Regression   - with balanced class weights, so rare rainy days count fully
  * Today's rain          - the simple benchmark: rain tomorrow = rain today
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from weather_data import FEATURES, RAIN_MM

BASELINE = "Today's rain (simple guess)"


def _log_precip(X):
    X = X.copy()
    X["precip"] = np.log1p(X["precip"])
    return X


def run_rain(train, test, threshold=0.5):
    X_train, y_train = train[FEATURES], train["rain_tomorrow"]
    X_test, y_test = test[FEATURES], test["rain_tomorrow"].to_numpy()

    nb = make_pipeline(FunctionTransformer(_log_precip), StandardScaler(), GaussianNB())
    nb.fit(X_train, y_train)
    logreg = make_pipeline(StandardScaler(),
                           LogisticRegression(class_weight="balanced", max_iter=1000))
    logreg.fit(X_train, y_train)

    preds = {
        "Naive Bayes": (nb.predict_proba(X_test)[:, 1] >= threshold).astype(int),
        "Logistic Regression": logreg.predict(X_test),
        BASELINE: (test["precip"] >= RAIN_MM).astype(int).to_numpy(),
    }
    table = pd.DataFrame([
        {"Model": name,
         "Accuracy": accuracy_score(y_test, p),
         "Precision": precision_score(y_test, p, zero_division=0),
         "Recall": recall_score(y_test, p),
         "F1": f1_score(y_test, p)}
        for name, p in preds.items()
    ])
    return {"table": table, "preds": preds, "y_true": y_test, "threshold": threshold}
