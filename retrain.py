"""Retrain only when needed, and keep the new model only if it is better.

python retrain.py             -> real data
python retrain.py --simulate  -> practice run with a fake bad month
"""
import shutil
import sys

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

SIMULATE = "--simulate" in sys.argv

df = pd.read_csv("Food_Delivery_Time_Prediction.csv").sort_values("Order_Date")
df = df.reset_index(drop=True)
current = joblib.load("eta_model.pkl")

month = df["Order_Date"].str[:7]
last = month == month.max()

if SIMULATE:
    df.loc[last, "Road_Distance_km"] *= 1.3
    df.loc[last, "Time_taken_min"] = (df.loc[last, "Time_taken_min"] * 1.3).round()
    print("SIMULATION: last month changed on purpose")

unused = ["Order_ID", "Order_Date", "Average_Speed_kmph",
          "Delivery_Distance_Category", "Time_taken_min"]
X = df.drop(columns=unused)
y = df["Time_taken_min"]

# random half of the last month for learning, the other half for the exam
learn = df[last].sample(frac=0.5, random_state=1).index
exam = df[last].index.difference(learn)


def error_of(model, rows):
    return mean_absolute_error(y.loc[rows], model.predict(X.loc[rows]))


# normal error = what the model got on the months before the last one
start = int(len(df) * 0.8)
normal_error = error_of(current, df.index[(df.index >= start) & ~last])
current_error = error_of(current, exam)
print(f"Normal error: {normal_error:.2f} | Last month error: {current_error:.2f}")

if current_error <= normal_error * 1.2:
    print("Model is still fine. No retraining needed.")
    sys.exit()

# try two new models and pick the better one
choices = {
    "all data": df.index[~last].union(learn),
    "last month only": learn,
}
results = {}
for name, rows in choices.items():
    model = clone(current).fit(X.loc[rows], y.loc[rows])
    results[name] = (error_of(model, exam), model)
    print(f"New model ({name}): {results[name][0]:.2f}")

best = min(results, key=lambda n: results[n][0])
best_error, best_model = results[best]

if best_error >= current_error:
    print("New models are not better. Keeping the current model.")
elif SIMULATE:
    joblib.dump(best_model, "eta_model_simulated.pkl")
    print(f"'{best}' wins. Saved as eta_model_simulated.pkl (real model untouched).")
else:
    shutil.copy("eta_model.pkl", "eta_model_backup.pkl")
    joblib.dump(best_model, "eta_model.pkl")
    print(f"'{best}' wins. eta_model.pkl updated (old one saved as backup).")
    print("Restart the API to use the new model.")