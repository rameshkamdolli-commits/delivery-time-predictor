# Delivery Time Predictor

Predicts food delivery time (ETA) from order, restaurant, rider, traffic and weather details.

**Live demo:** ADD_YOUR_STREAMLIT_LINK

## How it works
Locally: Streamlit screen (`app.py`) -> FastAPI (`main.py`) -> XGBoost model (`eta_model.pkl`).
The online demo has no separate API, so the screen uses the model directly.

## Results
Trained on the oldest 80% of 50,000 orders, tested on the newest 20%.

| Model | Average error (minutes) |
|---|---|
| Guess the average | 27.55 |
| Linear Regression | 6.41 |
| XGBoost | 2.58 |

## Monitoring and retraining
- `monitor.py` checks error and average distance month by month and raises an alert.
- `retrain.py` retrains only when error rises, and replaces the model only if the new one is better.
- In a **simulated** bad month (distance and time increased by 30%), error was 11.42 minutes.
  Retraining on half of that month brought it to 4.52 on the other half.

## Limitations
- The public dataset looks synthetic, so real-world error would likely be higher.
- The drift example is simulated, not real.

## Run it
Download the dataset from Kaggle: ADD_DATASET_LINK
Save it as `Food_Delivery_Time_Prediction.csv`, then:

    pip install -r requirements.txt
    python train.py
    uvicorn main:app
    streamlit run app.py    # in a second terminal
