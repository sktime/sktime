"""Build the small sales file used in the forecasting tutorials from raw M5 data.

Source: M5 Forecasting - Accuracy (Walmart), licence CC BY 4.0,
https://zenodo.org/records/12636070

Usage: python prepare_m5_subset.py <folder with the m5 csv files>

Keeps 8 food items of store CA_1 (two departments, four items each). The items were
picked because they sell on most days and have no gaps in the price history.
The file has one row per item and day.
"""

import sys
from pathlib import Path

import pandas as pd

ITEMS = {
    "FOODS_2": ["FOODS_2_019", "FOODS_2_197", "FOODS_2_276", "FOODS_2_347"],
    "FOODS_3": ["FOODS_3_473", "FOODS_3_586", "FOODS_3_681", "FOODS_3_697"],
}
items = [i for dept in ITEMS.values() for i in dept]

raw = Path(sys.argv[1])
sales = pd.read_csv(raw / "sales_train_evaluation.csv")
sales = sales[(sales["store_id"] == "CA_1") & sales["item_id"].isin(items)]
calendar = pd.read_csv(raw / "calendar.csv").set_index("d")
prices = pd.read_csv(raw / "sell_prices.csv")
prices = prices[prices["store_id"] == "CA_1"]

days = [c for c in sales.columns if c.startswith("d_")]
long = sales.melt(
    id_vars=["dept_id", "item_id"], value_vars=days, var_name="d", value_name="sales"
)
long = long.join(
    calendar[["date", "wm_yr_wk", "snap_CA", "event_name_1"]], on="d"
).merge(prices[["item_id", "wm_yr_wk", "sell_price"]], on=["item_id", "wm_yr_wk"])

long = long.rename(
    columns={
        "dept_id": "dept",
        "item_id": "item",
        "snap_CA": "snap",
        "event_name_1": "event",
    }
)
long["event"] = long["event"].fillna("")
long = long.sort_values(["dept", "item", "date"])
long[["date", "dept", "item", "sales", "sell_price", "snap", "event"]].to_csv(
    Path(__file__).parent / "m5_ca1_foods.csv", index=False
)
