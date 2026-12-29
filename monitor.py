"""Check month by month whether the model is still doing well.

python monitor.py             -> real data
python monitor.py --simulate  -> fake a bad last month, to see the alerts
"""
import sys

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("Food_Delivery_Time_Prediction.csv").sort_values("Order_Date")
model = joblib.load("eta_model.pkl")

cut = int(len(df) * 0.8)
old = df.iloc[:cut]          # the model learned from these
new = df.iloc[cut:].copy()   # the model has never trained on these
new["Month"] = new["Order_Date"].str[:7]

if "--simulate" in sys.argv:
    last = new["Month"] == new["Month"].max()
    new.loc[last, "Road_Distance_km"] *= 1.3
    new.loc[last, "Time_taken_min"] = (new.loc[last, "Time_taken_min"] * 1.3).round()
    print("SIMULATION: last month changed on purpose\n")

unused = ["Order_ID", "Order_Date", "Average_Speed_kmph",
          "Delivery_Distance_Category", "Time_taken_min", "Month"]


def error_of(data):
    X = data.drop(columns=unused, errors="ignore")
    return mean_absolute_error(data["Time_taken_min"], model.predict(X))


normal_error = error_of(df.iloc[cut:])
old_distance = old["Road_Distance_km"].mean()

rows = []
for month, data in new.groupby("Month"):
    error = error_of(data)
    distance = data["Road_Distance_km"].mean()

    problems = []
    if error > normal_error * 1.2:
        problems.append("error up")
    if abs(distance - old_distance) > old_distance * 0.1:
        problems.append("distance changed")

    rows.append({
        "Month": month,
        "Orders": len(data),
        "Error_min": round(error, 2),
        "Avg_distance_km": round(distance, 1),
        "Status": "ALERT: " + ", ".join(problems) if problems else "OK",
    })

report = pd.DataFrame(rows)
print(report.to_string(index=False))

name = "report_simulated.csv" if "--simulate" in sys.argv else "report.csv"
report.to_csv(name, index=False)
print("\nSaved", name)