import streamlit as st
import pandas as pd
import requests
from sklearn.tree import DecisionTreeClassifier
from datetime import date, timedelta

st.set_page_config(page_title="Weather Predictor", page_icon="🌤️")

st.title("🌤️ Temperature & Season Predictor")
st.write("Predict the season using Machine Learning.")

city = st.text_input("Enter Indian City Name", "Indore")

def get_season(month):
    if month in [12, 1, 2]:
        return 0
    elif month in [3, 4, 5, 6]:
        return 1
    elif month in [7, 8, 9]:
        return 2
    else:
        return 3

seasons = {
    0: "Winter ❄️",
    1: "Summer ☀️",
    2: "Monsoon 🌧️",
    3: "Post-Monsoon 🍂"
}

if st.button("Predict Weather"):

    try:
        with st.spinner("Fetching weather data..."):

            # Find city coordinates
            geo_url = "https://geocoding-api.open-meteo.com/v1/search"

            geo_params = {
                "name": city,
                "count": 10,
                "language": "en",
                "format": "json",
                "countryCode": "IN"
            }

            geo_response = requests.get(
                geo_url, params=geo_params, timeout=20
            )
            geo_response.raise_for_status()

            geo_data = geo_response.json()

            if not geo_data.get("results"):
                st.error("City not found!")
                st.stop()

            location = geo_data["results"][0]
            lat = location["latitude"]
            lon = location["longitude"]

            # Get current temperature
            weather_url = "https://api.open-meteo.com/v1/forecast"

            weather_params = {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m",
                "timezone": "auto"
            }

            weather_response = requests.get(
                weather_url, params=weather_params, timeout=20
            )
            weather_response.raise_for_status()

            temperature = weather_response.json()["current"]["temperature_2m"]

            # Get historical data
            history_url = "https://archive-api.open-meteo.com/v1/archive"

            history_params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": "2018-01-01",
                "end_date": (
                    date.today() - timedelta(days=5)
                ).isoformat(),
                "daily": "temperature_2m_mean",
                "timezone": "auto"
            }

            history_response = requests.get(
                history_url, params=history_params, timeout=45
            )
            history_response.raise_for_status()

            historical_data = history_response.json()["daily"]

            # Create dataset
            df = pd.DataFrame({
                "month": pd.to_datetime(
                    historical_data["time"]
                ).month,
                "temperature": historical_data["temperature_2m_mean"]
            })

            df.dropna(inplace=True)

            # Assign season labels
            df["season"] = df["month"].apply(get_season)

            # Train Decision Tree model
            X = df[["month", "temperature"]]
            y = df["season"]

            model = DecisionTreeClassifier(
                max_depth=4,
                random_state=42
            )

            model.fit(X, y)

            # Predict season
            current_month = date.today().month

            input_data = pd.DataFrame(
                [[current_month, temperature]],
                columns=["month", "temperature"]
            )

            prediction = model.predict(input_data)[0]

        # Display results
        st.success(f"Weather found for {location['name']}!")

        col1, col2 = st.columns(2)

        col1.metric("Temperature", f"{temperature} °C")
        col2.metric("Predicted Season", seasons[prediction])

        st.divider()

        st.subheader("ML Model Details")
        st.write("Algorithm: Decision Tree Classifier")
        st.write(f"City: {location['name']}")
        st.write(f"Historical Records: {len(df)}")
        st.write("Input Features: Month and Temperature")

    except requests.exceptions.RequestException:
        st.error("API connection failed. Check your internet.")

    except Exception as e:
        st.error(f"Error: {e}")

with st.expander("About Project"):
    st.write("""
    This project uses historical weather data to predict seasons.

    Technologies:
    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Decision Tree
    - Open-Meteo API
    """)