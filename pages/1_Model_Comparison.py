import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score

DATA_PATH = Path(__file__).parent.parent / "data" / "raw" / "restaurant_inventory_100days.csv"
features = ["lag_1", "lag_2", "lag_3", "lag_7", "roll_3", "roll_7", "day_num"]
risk_features = ["Current_Stock", "Reorder_Level", "Daily_Usage", "Lead_Time",
                 "Price_per_Unit", "Seasonal_Factor", "day_num"]

st.title("Model comparison")
st.write("Models are trained on the first 80 days and tested on the last 20 days (time-based split).")


@st.cache_data
def compare():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df = df.sort_values(["Item_ID", "Date"]).reset_index(drop=True)
    g = df.groupby("Item_ID")["Daily_Usage"]
    for k in [1, 2, 3, 7]:
        df[f"lag_{k}"] = g.shift(k)
    df["roll_3"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    df["roll_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["day_num"] = df["Date"].dt.dayofweek
    data = df.dropna(subset=features).reset_index(drop=True)

    cutoff = df["Date"].sort_values().unique()[79]
    train, test = data[data["Date"] <= cutoff], data[data["Date"] > cutoff]
    y_tr, y_te = train["Daily_Usage"], test["Daily_Usage"]

    def score(name, pred):
        return [name, mean_absolute_error(y_te, pred),
                np.sqrt(mean_squared_error(y_te, pred)), r2_score(y_te, pred)]

    sc = StandardScaler().fit(train[features])
    rows = [score("Baseline: last value", test["lag_1"]),
            score("Baseline: 7-day average", test["roll_7"]),
            score("Linear Regression", LinearRegression().fit(train[features], y_tr).predict(test[features])),
            score("Decision Tree", DecisionTreeRegressor(max_depth=4, random_state=42)
                  .fit(train[features], y_tr).predict(test[features])),
            score("KNN", KNeighborsRegressor(n_neighbors=7)
                  .fit(sc.transform(train[features]), y_tr).predict(sc.transform(test[features])))]
    reg = pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "R2"])

    data["Waste_Risk"] = pd.cut(data["Waste_Percentage"], bins=[-1, 2, 3.5, 100],
                                labels=["Low", "Medium", "High"], right=False)
    train, test = data[data["Date"] <= cutoff], data[data["Date"] > cutoff]
    yc_tr, yc_te = train["Waste_Risk"], test["Waste_Risk"]
    majority = yc_tr.mode()[0]
    sc2 = StandardScaler().fit(train[risk_features])
    tree = DecisionTreeClassifier(max_depth=4, random_state=42).fit(train[risk_features], yc_tr)
    knn = KNeighborsClassifier(n_neighbors=7).fit(sc2.transform(train[risk_features]), yc_tr)
    clf = pd.DataFrame([
        [f"Baseline: always {majority}", (yc_te == majority).mean()],
        ["Decision Tree", accuracy_score(yc_te, tree.predict(test[risk_features]))],
        ["KNN", accuracy_score(yc_te, knn.predict(sc2.transform(test[risk_features])))]],
        columns=["Model", "Accuracy"])
    return reg, clf, len(train), len(test)


reg, clf, n_train, n_test = compare()
st.caption(f"Training rows: {n_train}, test rows: {n_test}")

st.header("1. Usage forecasting models")
st.dataframe(reg.round(3), use_container_width=True, hide_index=True)
st.bar_chart(reg.set_index("Model")["MAE"])
st.caption("MAE = average error in usage units (lower is better). R2 closer to 1 is better; negative is worse than the average.")

best = reg.loc[reg["MAE"].idxmin()]
st.success(f"Lowest error: {best['Model']} (MAE {best['MAE']:.3f}, RMSE {best['RMSE']:.3f}, R2 {best['R2']:.3f})")

st.subheader("Why the Decision Tree was chosen")
st.markdown("""
- **Best scores:** lowest MAE and RMSE and highest R2 of all models tested.
- **Beats both baselines:** the last-value guess is very noisy, and the 7-day average is a strong baseline that Linear Regression barely improves on.
- **KNN is worse than the 7-day average:** days that look similar do not predict usage well in this data.
- **Easy to explain:** a depth-4 tree is a short set of if-then rules the manager can follow.
- **Controlled complexity:** limiting the depth reduces overfitting on a small dataset.
- **Honest limit:** the margin over the 7-day average is small and the test set has only 200 rows, so the lead could partly be luck. Daily usage in this dataset is very noisy.
""")

st.header("2. Wastage-risk classifiers")
st.dataframe(clf.round(3), use_container_width=True, hide_index=True)
st.markdown("""
Neither classifier beat the always-guess-the-majority-class baseline, so waste risk
cannot be predicted reliably from stock, usage, price and lead time in this dataset.
For that reason the app does not use this model for alerts. Its alerts (low stock, reorder soon,
excess stock) use transparent rules based on the usage forecast.
""")
