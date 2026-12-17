"""
temperature_models.py
---------------------
Predicts tomorrow's highest temperature (a number) with:
  * Today's temperature  - the simple benchmark every model must beat
  * Linear Regression    - a weighted sum of the features
  * KNN regression       - the average of the 10 most similar past days
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from weather_data import FEATURES

BASELINE = "Today's temperature (simple guess)"


def run_temperature(train, test):
    X_train, y_train = train[FEATURES], train["target_tmax_next_day"]
    X_test, y_test = test[FEATURES], test["target_tmax_next_day"].to_numpy()

    lr = LinearRegression().fit(X_train, y_train)
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10))
    knn.fit(X_train, y_train)

    preds = {
        BASELINE: X_test["tmax"].to_numpy(),
        "Linear Regression": lr.predict(X_test),
        "KNN (k=10)": knn.predict(X_test),
    }
    table = pd.DataFrame([
        {"Model": name,
         "MAE (°C)": mean_absolute_error(y_test, p),
         "RMSE (°C)": root_mean_squared_error(y_test, p)}
        for name, p in preds.items()
    ])
    coefs = pd.Series(lr.coef_, index=FEATURES, name="coefficient")
    return {"table": table, "preds": preds, "y_true": y_test,
            "dates": test["time"].to_numpy(), "coefs": coefs}
