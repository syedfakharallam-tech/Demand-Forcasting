import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = Path(__file__).parent / "data" / "raw" / "restaurant_inventory_100days.csv"

st.set_page_config(page_title="Restaurant Inventory Assistant", layout="wide")
st.title("Restaurant Inventory, Demand Forecasting & Waste Management")
st.caption("Data: Restaurant Inventory Management Dataset (100 Days), Kaggle, sujaldhanwani")

features = ["lag_1", "lag_2", "lag_3", "lag_7", "roll_3", "roll_7", "day_num"]


@st.cache_data
def build_forecast():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df = df.sort_values(["Item_ID", "Date"]).reset_index(drop=True)

    g = df.groupby("Item_ID")["Daily_Usage"]
    for k in [1, 2, 3, 7]:
        df[f"lag_{k}"] = g.shift(k)
    df["roll_3"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    df["roll_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["day_num"] = df["Date"].dt.dayofweek

    data = df.dropna(subset=features)
    model = DecisionTreeRegressor(max_depth=4, random_state=42)
    model.fit(data[features], data["Daily_Usage"])

    last_date = df["Date"].max()
    rows = []
    for item_id, g_item in df.groupby("Item_ID"):
        hist = list(g_item["Daily_Usage"])
        name = g_item["Item_Name"].iloc[0]
        for step in range(1, 8):
            d = last_date + pd.Timedelta(days=step)
            x = pd.DataFrame([[hist[-1], hist[-2], hist[-3], hist[-7],
                               np.mean(hist[-3:]), np.mean(hist[-7:]), d.dayofweek]],
                             columns=features)
            pred = model.predict(x)[0]
            hist.append(pred)
            rows.append([item_id, name, d, pred])
    fc = pd.DataFrame(rows, columns=["Item_ID", "Item_Name", "Date", "Forecast_Usage"])

    latest = df[df["Date"] == last_date][["Item_ID", "Item_Name", "Unit", "Current_Stock",
                                          "Reorder_Level", "Lead_Time", "Price_per_Unit"]]
    daily = fc.groupby("Item_ID", as_index=False)["Forecast_Usage"].mean()
    daily = daily.rename(columns={"Forecast_Usage": "Daily_Forecast"})
    plan = latest.merge(daily, on="Item_ID").reset_index(drop=True)
    return plan, fc


def decide(row, stock, cover_days):
    daily, lead, safety = row["Daily_Forecast"], row["Lead_Time"], row["Reorder_Level"]
    cover = stock / daily
    reorder_point = daily * lead + safety
    need = daily * (lead + cover_days)
    order = 0.0 if stock > reorder_point else max(0.0, need + safety - stock)
    alert = "OK"
    if cover > 7:
        alert = "Excess stock"
    if stock < safety or cover < lead:
        alert = "Low stock"
    if alert == "OK" and order > 0:
        alert = "Reorder soon"
    return cover, reorder_point, order, alert


plan, fc = build_forecast()
cover_days = st.sidebar.slider("Cover days after delivery", 1, 7, 3)

tab1, tab2 = st.tabs(["Daily report", "Check an ingredient"])

with tab1:
    results = [decide(r, r["Current_Stock"], cover_days) for _, r in plan.iterrows()]
    report = plan.copy()
    report[["Stock_Cover_Days", "Reorder_Point", "Order_Qty", "Alert"]] = pd.DataFrame(results, index=plan.index)
    report["Order_Qty"] = report["Order_Qty"].round(1)
    report["Order_Cost"] = (report["Order_Qty"] * report["Price_per_Unit"]).round(0)
    report = report[["Item_Name", "Unit", "Current_Stock", "Reorder_Level", "Lead_Time",
                     "Daily_Forecast", "Stock_Cover_Days", "Alert", "Order_Qty", "Order_Cost"]].round(2)
    st.dataframe(report, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", report.to_csv(index=False), "daily_report.csv", "text/csv")
    c2.download_button("Download JSON", report.to_json(orient="records", indent=2),
                       "daily_report.json", "application/json")

with tab2:
    item = st.selectbox("Ingredient", plan["Item_Name"])
    r = plan[plan["Item_Name"] == item].iloc[0]
    stock = st.number_input("Current stock", min_value=0.0, value=float(r["Current_Stock"]),
                            key=f"stock_{item}")
    cover, rp, order, alert = decide(r, stock, cover_days)

    a, b, c, d = st.columns(4)
    a.metric("Forecast usage / day", f"{r['Daily_Forecast']:.2f} {r['Unit']}")
    b.metric("Reorder level", f"{r['Reorder_Level']:.2f}")
    c.metric("Reorder point", f"{rp:.2f}")
    d.metric("Stock cover (days)", f"{cover:.1f}", f"lead time {r['Lead_Time']} days", delta_color="off")
    st.subheader(f"Alert: {alert}")
    st.write(f"Order quantity: **{order:.1f} {r['Unit']}**  (cost {order * r['Price_per_Unit']:.0f})")
    st.line_chart(fc[fc["Item_Name"] == item].set_index("Date")["Forecast_Usage"])