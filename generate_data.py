"""
Generates a synthetic-but-realistic housing dataset.

Why synthetic: this environment's network is locked to package registries only,
so it can't reach public dataset hosts (e.g. Kaggle, figshare) at runtime.
Instead we simulate housing data using real-world price relationships
(square footage, bedrooms, bathrooms, age, lot size, garage, location quality,
condition) with realistic noise, so the model learns genuine, sensible patterns.

If you have your own CSV, just replace data/housing.csv with it (same columns)
and re-run train_model.py.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 3000

sqft = np.random.normal(1800, 650, N).clip(400, 6000)
bedrooms = np.clip(np.round(sqft / 550 + np.random.normal(0, 0.7, N)), 1, 7)
bathrooms = np.clip(np.round(bedrooms * 0.75 + np.random.normal(0, 0.5, N)), 1, 5)
age = np.random.uniform(0, 80, N)
lot_size = (sqft * np.random.uniform(1.2, 3.5, N)).clip(1000, 20000)
garage = np.random.choice([0, 1, 2, 3], N, p=[0.15, 0.35, 0.4, 0.10])
location_score = np.random.uniform(1, 10, N)   # 1 = rural/undesirable, 10 = prime
condition = np.random.uniform(1, 10, N)        # 1 = needs work, 10 = pristine

base_price = (
    sqft * 145
    + bedrooms * 6000
    + bathrooms * 9000
    - age * 900
    + lot_size * 3.2
    + garage * 5500
    + location_score * 14000
    + condition * 6000
    + 15000
)

noise = np.random.normal(0, 22000, N)
price = (base_price + noise).clip(45000, None)

df = pd.DataFrame({
    "sqft": sqft.round(0).astype(int),
    "bedrooms": bedrooms.astype(int),
    "bathrooms": bathrooms.astype(int),
    "age_years": age.round(1),
    "lot_size": lot_size.round(0).astype(int),
    "garage_spaces": garage.astype(int),
    "location_score": location_score.round(1),
    "condition_score": condition.round(1),
    "price": price.round(0).astype(int),
})

df.to_csv("/home/claude/house-price-app/data/housing.csv", index=False)
print(f"Generated {len(df)} rows")
print(df.describe())
