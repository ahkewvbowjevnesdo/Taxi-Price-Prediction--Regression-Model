import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

model = joblib.load("C:/Users/user/Regression - Pr 01/Taxi_Price_Prediction.pkl")

st.set_page_config(page_title="Taxi Price Prediction", layout="centered")
st.title("Taxi Price Prediction Model")

time_of_day =  st.selectbox("Time of day", ["Morning","Afternoon","Evening","Night"])
day_of_week = st.selectbox("Day of week", ["Weekday","Weekend"])
traffic = st.selectbox("Traffic conditions", ["Low","Medium","High"])
weather = st.selectbox("Weather",["Clear","Rain","Snow"])

trip_distance = st.number_input("Trip distance (km)", min_value=0.0, max_value=100.0, value=5.0)
base_fare = st.number_input("Base fare", min_value=0.0, value=50.0)
per_km_rate = st.number_input("Per km rate", min_value=0.0, value=10.0)
per_min_rate = st.number_input("Per min rate", min_value=0.0, value=20.0)
trip_dur_min = st.number_input("Trip duration minute", min_value=0.0, max_value=300.0, value=30.0)

if st.button("Predict"):

    encoders = joblib.load("encoders.pkl")
    columns_for_encoding = ["Time_of_Day", "Day_of_Week", "Traffic_Conditions", "Weather"]

    
    input = pd.DataFrame([{
        "Time_of_Day": time_of_day,
        "Day_of_Week": day_of_week,
        "Traffic_Conditions": traffic,
        "Weather": weather,
        "Trip_Distance_km": trip_distance,
        "Base_Fare": base_fare,
        "Per_Km_Rate": per_km_rate,
        "Per_Minute_Rate": per_min_rate,
        "Trip_Duration_Minutes": trip_dur_min
    }])

    
    for col in columns_for_encoding:
        input[col] = encoders[col].transform(input[col])

    
    output = model.predict(input)[0]
    st.success(f"Estimated Trip Price: ₹{output:.2f}")
