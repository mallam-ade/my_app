import streamlit as st
import joblib

model = joblib.load("linear_regression_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("My Machine Learning Application")
st.write("Enter the number of hours you studied to predict the text score.")

hours = st.number_input("Hours studied: ", min_value=0.0, step=1.0)


if st.button("Predict"):
    try:
        data = [[hours]]
        scaled_data = scaler.transform(data)
        prediction = model.predict(scaled_data)
        st.write(f"The predicted test score = {prediction[0]:.2f}")
    except Exception as e:
        st.error(f"Error: {e}")
