# House Price Estimator

A full-stack app: a trained regression model, a Flask API that serves it, and a
web front end for entering house specs and getting an instant price estimate.

## Project structure

```
house-price-app/
├── data/
│   ├── generate_data.py     # builds a synthetic-but-realistic housing dataset
│   └── housing.csv          # generated dataset (3,000 rows)
├── model/
│   ├── train_model.py       # trains + evaluates the model, saves artifacts
│   ├── house_price_model.pkl  # trained model (generated)
│   ├── scaler.pkl             # fitted feature scaler (generated)
│   └── metrics.json           # evaluation metrics (generated)
├── backend/
│   └── app.py                # Flask API: /predict, /health, /metrics
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── requirements.txt
```

## How it works

1. **Data** — `data/generate_data.py` builds a dataset of 3,000 houses with
   realistic relationships between square footage, bedrooms, bathrooms, age,
   lot size, garage spaces, location quality, and condition, then a price.
   Swap this file out with your own CSV (same columns) if you have real data.
2. **Training** — `model/train_model.py` splits the data, trains both a
   Linear Regression and a Random Forest, evaluates them (R², MAE, RMSE), and
   saves whichever performs better as `house_price_model.pkl`.
3. **Backend** — `backend/app.py` loads the saved model and exposes a
   `/predict` endpoint that accepts house features as JSON and returns a
   price estimate with a rough range.
4. **Frontend** — a static page that posts your inputs to the backend and
   displays the estimate.

## Running it locally

```bash
pip install -r requirements.txt

# 1. generate the dataset (only needed once, or to regenerate)
python3 data/generate_data.py

# 2. train the model
python3 model/train_model.py

# 3. start the API
python3 backend/app.py
# -> running at http://localhost:5000

# 4. open the frontend
# just open frontend/index.html in your browser
```

## Current model performance

Trained on an 80/20 split of the generated dataset:

| Model              | R²    | MAE      | RMSE     |
|---------------------|-------|----------|----------|
| Linear Regression    | 0.969 | $16,846  | $21,074  |
| Random Forest        | 0.948 | $21,756  | $27,504  |

Linear Regression was selected automatically since it scored higher.

## Using your own data

Replace `data/housing.csv` with your own file containing these columns:
`sqft, bedrooms, bathrooms, age_years, lot_size, garage_spaces,
location_score, condition_score, price`

Then re-run `model/train_model.py` to retrain on it.

## Notes

- This is a demo-grade model meant to show the full pipeline (data → train →
  serve → UI), not a production valuation tool.
- CORS is enabled on the backend so the static frontend can call it from a
  different origin/port.
