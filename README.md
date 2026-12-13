# Intelligent Restaurant Inventory, Demand Forecasting & Waste Management System

Programming for AI, Riphah International University.
Team: Fakhar Alam (72431), Ubaid Ullah (72438). Instructor: Mr. Musharaf.

A prototype that forecasts ingredient usage for one restaurant, raises stock alerts
and recommends purchase quantities.

## Features
- Forecasts daily ingredient usage for the next 7 days (Decision Tree)
- Alerts: low stock, reorder soon, excess stock
- Purchase recommendation from forecast, lead time and reorder level
- Streamlit app with CSV/JSON report download

## Data source
Restaurant Inventory Management Dataset (100 Days) by Sujal Dhanwani (sujaldhanwani), Kaggle.
https://www.kaggle.com/datasets/sujaldhanwani/restaurant-inventory-management-dataset-100-days
Licence: Apache License 2.0 (see LICENSE).
The CSV is used unmodified in data/raw; all cleaning is done in code.
Downloaded: DD Month YYYY

## Results
- Usage forecast (last 20 days as test set): Decision Tree MAE 1.385, RMSE 1.779, R2 0.202;
  7-day-average baseline MAE 1.453, RMSE 1.834, R2 0.151.
- Wastage-risk classifiers did not beat the majority-class baseline (accuracy 0.40 and 0.33 vs 0.48).
- K-Means split the ingredients into a high-usage group (Eggs, Milk) and the other eight.

## Limitations
- Only 100 days and 10 ingredients; daily usage is very noisy, so forecasts are close to typical levels.
- The dataset has no menu items, recipes, expiry dates or purchase history.
- Cover days (3) and the excess-stock limit (7 days) are assumptions.

## Run locally
pip install -r requirements.txt
streamlit run app.py
