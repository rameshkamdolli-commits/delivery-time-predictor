import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

df = pd.read_csv("Food_Delivery_Time_Prediction.csv")
df = df.drop(columns=["Order_ID", "Average_Speed_kmph",
                      "Delivery_Distance_Category"])

# oldest 80% of orders to learn, newest 20% to test
data = df.sort_values("Order_Date")
X = data.drop(columns=["Time_taken_min", "Order_Date"])
y = data["Time_taken_min"]

cut = int(len(data) * 0.8)
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y.iloc[:cut], y.iloc[cut:]

text_cols = list(X.select_dtypes(exclude="number").columns)

pipe = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), text_cols),
        remainder="passthrough"),
    XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05))

pipe.fit(X_train, y_train)
error = mean_absolute_error(y_test, pipe.predict(X_test))
print("Off by", round(error, 2), "minutes")

joblib.dump(pipe, "eta_model.pkl")
print("Saved eta_model.pkl")