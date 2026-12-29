from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Delivery Time Predictor")
model = joblib.load("eta_model.pkl")  # load once, when the API starts


# the details of one order (same names and order as the training data)
class Order(BaseModel):
    Order_Hour: int = 20
    Day_of_Week: str = "Friday"
    Is_Weekend: int = 0
    Is_Festival: int = 0
    Weather: str = "Rain"
    Pickup_Zone: str = "CBD"
    Dropoff_Zone: str = "Residential"
    Vehicle_Type: str = "Bike"
    Rider_Experience_Years: float = 3.0
    Rider_Rating: float = 4.0
    Restaurant_Rating: float = 4.2
    Cuisine_Type: str = "Biryani"
    Order_Items: int = 2
    Restaurant_Load: str = "Medium"
    Preparation_Time_Min: int = 20
    Road_Distance_km: float = 12.0
    Traffic_Level: str = "Moderate"
    Number_of_Signals: int = 8
    Delivery_Priority: str = "Normal"


@app.post("/predict")
def predict(order: Order):
    row = pd.DataFrame([order.model_dump()])
    minutes = float(model.predict(row)[0])
    return {"eta_minutes": round(minutes)}