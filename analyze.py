"""Monthly sales forecasting: seasonal-naive baseline vs ML models.

Approach: lag/rolling features (lag 1, 2, 3, 12 + 3-month rolling mean),
time-based split (train = first 30 months, test = last 6 months).
Baseline: seasonal naive — predict the same month last year.
Models: Random Forest, Gradient Boosting on the lag features.
Then a recursive 6-month forecast (Jan–Jun 2026) with the best model.

Run from the project root:
    python generate_data.py   # creates data/monthly_sales.csv
    python analyze.py

Outputs: figures/forecast.png, results/metrics.csv, results/forecast.csv
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "monthly_sales.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def make_features(df):
    """Lag/rolling features. Rows before lag-12 are dropped (need a full year)."""
    d = df.copy()
    d["month_num"] = pd.to_datetime(d["month"]).dt.month
    d["t"] = np.arange(len(d))
    d["lag_1"] = d["sales"].shift(1)
    d["lag_2"] = d["sales"].shift(2)
    d["lag_3"] = d["sales"].shift(3)
    d["lag_12"] = d["sales"].shift(12)
    d["rolling_mean_3"] = d["sales"].shift(1).rolling(3).mean()
    return d


def main():
    df = pd.read_csv(DATA)
    df["month"] = pd.to_datetime(df["month"])
    print(f"Months: {df['month'].dt.strftime('%Y-%m').iloc[0]} to "
          f"{df['month'].dt.strftime('%Y-%m').iloc[-1]} ({len(df)} rows)")
    print(f"Sales: mean {df['sales'].mean():,.0f}, "
          f"min {df['sales'].min():,.0f}, max {df['sales'].max():,.0f}")

    feat = make_features(df).dropna().reset_index(drop=True)
    feature_cols = ["month_num", "t", "lag_1", "lag_2", "lag_3", "lag_12",
                    "rolling_mean_3"]

    # Time-based split: last 6 months are the test set.
    split = len(feat) - 6
    train, test = feat.iloc[:split], feat.iloc[split:]
    print(f"\nTrain: {len(train)} months "
          f"({train['month'].dt.strftime('%Y-%m').iloc[0]}–"
          f"{train['month'].dt.strftime('%Y-%m').iloc[-1]}), "
          f"test: {len(test)} months "
          f"({test['month'].dt.strftime('%Y-%m').iloc[0]}–"
          f"{test['month'].dt.strftime('%Y-%m').iloc[-1]})")

    # Seasonal naive baseline: same month last year.
    baseline_pred = test["lag_12"].values
    y_test = test["sales"].values

    def report(name, pred):
        mae = mean_absolute_error(y_test, pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        print(f"{name}: MAE={mae:,.0f}, RMSE={rmse:,.0f}")
        return {"model": name, "mae": round(mae, 2), "rmse": round(rmse, 2)}

    rows = [report("Seasonal naive (same month last year)", baseline_pred)]

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    test_preds = {}
    for name, model in models.items():
        model.fit(train[feature_cols], train["sales"])
        pred = model.predict(test[feature_cols])
        test_preds[name] = pred
        rows.append(report(name, pred))

    metrics = pd.DataFrame(rows).set_index("model")
    print("\n=== Test-set metrics (last 6 months) ===")
    print(metrics)
    metrics.to_csv(RES / "metrics.csv")

    best_name = metrics["rmse"].idxmin()
    print(f"\nBest model by RMSE: {best_name}")
    best_model = models[best_name]

    # Recursive 6-month forecast (Jan–Jun 2026) with the best model.
    history = df[["month", "sales"]].copy()
    future_months = pd.date_range("2026-01-01", periods=6, freq="MS")
    forecasts = []
    for i, m in enumerate(future_months):
        tmp = pd.concat(
            [history, pd.DataFrame({"month": [m], "sales": [np.nan]})],
            ignore_index=True)
        f = make_features(tmp).iloc[[-1]]
        pred = float(best_model.predict(f[feature_cols])[0])
        forecasts.append(pred)
        history = pd.concat(
            [history, pd.DataFrame({"month": [m], "sales": [pred]})],
            ignore_index=True)
    forecast_df = pd.DataFrame({
        "month": future_months.strftime("%Y-%m"),
        "forecast_sales": np.round(forecasts, 0).astype(int),
    })
    print("\n6-month forecast (Jan–Jun 2026):")
    print(forecast_df.to_string(index=False))
    forecast_df.to_csv(RES / "forecast.csv", index=False)

    # Plot: history, test actual vs best-model prediction, forecast.
    plt.figure(figsize=(10, 5))
    plt.plot(df["month"], df["sales"], marker="o", label="Actual sales")
    plt.plot(test["month"], test_preds[best_name], marker="s",
             linestyle="--", label=f"{best_name} — test predictions")
    plt.plot(future_months, forecasts, marker="^", linestyle="--",
             label=f"{best_name} — 6-month forecast")
    plt.axvline(test["month"].iloc[0], color="grey", linestyle=":",
                label="Train/test split")
    plt.xlabel("Month")
    plt.ylabel("Sales")
    plt.title("Monthly sales — actual, test predictions and 6-month forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "forecast.png", dpi=120)
    plt.close()
    print("\nSaved figures/forecast.png, results/metrics.csv, "
          "results/forecast.csv")


if __name__ == "__main__":
    main()
