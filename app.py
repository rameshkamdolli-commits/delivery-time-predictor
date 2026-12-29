import datetime as dt

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.title("🛵 Delivery Time Predictor")
st.write("Enter the order details and get the estimated delivery time.")

ZONES = ["Residential", "CBD", "Commercial", "Industrial", "Suburban"]
left, right = st.columns(2)

with left:
    date = st.date_input("Order date", dt.date.today())
    hour = st.slider("Order hour (0-23)", 0, 23, 20)
    festival = st.checkbox("Festival day")
    weather = st.selectbox("Weather", ["Clear", "Cloudy", "Rain", "Fog", "Storm"])
    traffic = st.selectbox("Traffic", ["Low", "Moderate", "High", "Severe"])
    distance = st.slider("Road distance (km)", 0.5, 70.0, 12.0)
    signals = st.slider("Traffic signals", 2, 18, 8)
    pickup = st.selectbox("Pickup zone", ZONES)
    dropoff = st.selectbox("Dropoff zone", ZONES)

with right:
    cuisine = st.selectbox("Cuisine", ["North Indian", "Biryani", "Pizza", "Chinese",
                                       "Burger", "South Indian", "Cafe", "Bakery",
                                       "Desserts"])
    items = st.slider("Number of items", 1, 7, 2)
    load = st.selectbox("Restaurant load", ["Low", "Medium", "High"])
    prep = st.slider("Preparation time (min)", 5, 51, 20)
    restaurant_rating = st.slider("Restaurant rating", 3.3, 5.0, 4.2)
    vehicle = st.selectbox("Vehicle", ["Bike", "Scooter", "Electric Scooter", "Bicycle"])
    experience = st.slider("Rider experience (years)", 0.1, 15.0, 3.0)
    rider_rating = st.slider("Rider rating", 3.2, 5.0, 4.0)
    priority = st.selectbox("Priority", ["Normal", "Priority", "VIP"])

if st.button("Predict delivery time", type="primary"):
    order = {
        "Order_Hour": hour,
        "Day_of_Week": date.strftime("%A"),
        "Is_Weekend": int(date.weekday() >= 5),
        "Is_Festival": int(festival),
        "Weather": weather,
        "Pickup_Zone": pickup,
        "Dropoff_Zone": dropoff,
        "Vehicle_Type": vehicle,
        "Rider_Experience_Years": experience,
        "Rider_Rating": rider_rating,
        "Restaurant_Rating": restaurant_rating,
        "Cuisine_Type": cuisine,
        "Order_Items": items,
        "Restaurant_Load": load,
        "Preparation_Time_Min": prep,
        "Road_Distance_km": distance,
        "Traffic_Level": traffic,
        "Number_of_Signals": signals,
        "Delivery_Priority": priority,
    }
    try:
        reply = requests.post(API_URL, json=order, timeout=10)
        reply.raise_for_status()
        st.success(f"Estimated delivery time: {reply.json()['eta_minutes']} minutes")
    except requests.RequestException:
        st.error("Could not get a prediction. Is the API running in another terminal?")