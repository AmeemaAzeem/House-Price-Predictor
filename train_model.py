"""
Trains a house price prediction model and saves it to disk.

Run:  python3 model/train_model.py
Produces:
  model/house_price_model.pkl   -- trained RandomForestRegressor
  model/scaler.pkl              -- StandardScaler fit on training features
  model/metrics.json            -- evaluation metrics for the README/frontend
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DATA_PATH = "/home/claude/house-price-app/data/housing.csv"
MODEL_DIR = "/home/claude/house-price-app/model"

FEATURES = [
    "sqft", "bedrooms", "bathrooms", "age_years",
    "lot_size", "garage_spaces", "location_score", "condition_score",
]
TARGET = "price"

df = pd.read_csv(DATA_PATH)
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

candidates = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(
        n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
    ),
}

results = {}
best_name, best_model, best_r2 = None, None, -np.inf

for name, model in candidates.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results[name] = {"r2": round(r2, 4), "mae": round(mae, 2), "rmse": round(rmse, 2)}
    print(f"{name}: R2={r2:.4f}  MAE=${mae:,.0f}  RMSE=${rmse:,.0f}")
    if r2 > best_r2:
        best_name, best_model, best_r2 = name, model, r2

print(f"\nBest model: {best_name} (R2={best_r2:.4f})")

joblib.dump(best_model, f"{MODEL_DIR}/house_price_model.pkl")
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

with open(f"{MODEL_DIR}/metrics.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "features": FEATURES,
        "results": results,
    }, f, indent=2)

print("\nSaved model, scaler, and metrics to /model")
