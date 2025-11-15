import pandas as pd
from flask import Flask, request, jsonify, render_template
import joblib
from datetime import datetime
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import os
import sys

# Define the features for the model
NUMERICAL_FEATURES = [
    "temperature_celsius",
    "rainfall_mm",
    "pressure_bar",
    "flow_rate_liters_per_sec",
    "leak_reported",
    "zone_population",
    "is_industrial_area",
    "hour",
    "is_weekend",
    "is_holiday",
    "year",
    "month",
    "day",
]
CATEGORICAL_FEATURES = ["location", "day_of_week_name"]
TARGET = "water_distributed_kiloliters"


def train_and_save_model():
    """
    Trains the XGBoost model and saves it along with the preprocessor and feature list.
    """
    print("Model files not found. Starting training process...")
    try:
        # Load the dataset with the corrected filename
        data_path = "redefined_water_distribution_lokoja.csv"
        df = pd.read_csv(data_path)
        print("Dataset loaded successfully.")

        # Ensure correct column names for the target and categorical features
        # Correct the 'Date' column to datetime objects and extract features
        df["Date_only"] = pd.to_datetime(df["Date"])
        df["year"] = df["Date_only"].dt.year
        df["month"] = df["Date_only"].dt.month
        df["day"] = df["Date_only"].dt.day
        df["day_of_week_name"] = df["Date_only"].dt.day_name()
        df["is_weekend"] = (
            df["day_of_week_name"].isin(["Saturday", "Sunday"]).astype(int)
        )
        df["is_holiday"] = 0  # Placeholder for now

        # Define features (X) and target (y)
        X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
        y = df[TARGET]

        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # One-hot encode the categorical features
        preprocessor = OneHotEncoder(handle_unknown="ignore")
        X_train_encoded = preprocessor.fit_transform(X_train[CATEGORICAL_FEATURES])

        # Get feature names from the preprocessor
        feature_names = preprocessor.get_feature_names_out(CATEGORICAL_FEATURES)
        X_train_encoded_df = pd.DataFrame(
            X_train_encoded.toarray(), columns=feature_names, index=X_train.index
        )

        # Drop original categorical columns and concatenate with encoded ones
        X_train_numerical = X_train.drop(CATEGORICAL_FEATURES, axis=1)
        X_train_final = pd.concat([X_train_numerical, X_train_encoded_df], axis=1)

        # Train the XGBoost model
        model = XGBRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        )
        model.fit(X_train_final, y_train)

        # Save the trained model, preprocessor, and the list of training features
        joblib.dump(model, "water_forecasting_model.pkl")
        joblib.dump(preprocessor, "water_preprocessor.pkl")
        joblib.dump(X_train_final.columns.tolist(), "training_features.pkl")

        print("Model training complete and files saved successfully.")

    except Exception as e:
        print(f"Error during model training: {e}", file=sys.stderr)
        return False
    return True


# Load the trained model and the preprocessor
if not all(
    os.path.exists(f)
    for f in [
        "water_forecasting_model.pkl",
        "water_preprocessor.pkl",
        "training_features.pkl",
    ]
):
    success = train_and_save_model()
    if not success:
        sys.exit("Training failed. Please check the error logs.")

try:
    model = joblib.load("water_forecasting_model.pkl")
    preprocessor = joblib.load("water_preprocessor.pkl")
    training_features = joblib.load("training_features.pkl")
    print("Model files loaded successfully.")
except Exception as e:
    sys.exit(f"Failed to load model files: {e}")

app = Flask(__name__, template_folder="templates")


@app.route("/")
def home():
    """Renders the main HTML page for the application."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Receives input data via a POST request and returns a water distribution forecast.
    """
    try:
        data = request.json

        # Validate that the required data fields are present and have the correct types
        required_fields = {
            "location": str,
            "temperature_celsius": (int, float),
            "rainfall_mm": (int, float),
            "pressure_bar": (int, float),
            "flow_rate_liters_per_sec": (int, float),
            "leak_reported": int,
            "zone_population": int,
            "is_industrial_area": int,
            "date": str,
            "hour": int,
        }

        for field, expected_type in required_fields.items():
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
            if not isinstance(data[field], expected_type):
                return (
                    jsonify(
                        {
                            "error": f"Invalid data type for field '{field}'. Expected {expected_type}, got {type(data[field])}"
                        }
                    ),
                    400,
                )

        # Convert date to datetime object to extract features
        try:
            input_date = datetime.strptime(data["date"], "%Y-%m-%d")
        except ValueError:
            return (
                jsonify({"error": "Invalid date format. Please use YYYY-MM-DD."}),
                400,
            )

        # Create a dictionary for the input data
        input_data = {
            "location": data["location"],
            "temperature_celsius": data["temperature_celsius"],
            "rainfall_mm": data["rainfall_mm"],
            "pressure_bar": data["pressure_bar"],
            "flow_rate_liters_per_sec": data["flow_rate_liters_per_sec"],
            "leak_reported": data["leak_reported"],
            "zone_population": data["zone_population"],
            "is_industrial_area": data["is_industrial_area"],
            "hour": data["hour"],
            "is_weekend": 1 if input_date.weekday() >= 5 else 0,
            "is_holiday": 0,
            "year": input_date.year,
            "month": input_date.month,
            "day": input_date.day,
            "day_of_week_name": input_date.strftime("%A"),
        }

        # Create a DataFrame from the input data
        input_df = pd.DataFrame([input_data])

        # One-hot encode the categorical features using the preprocessor
        input_categorical = preprocessor.transform(input_df[CATEGORICAL_FEATURES])

        try:
            feature_names = preprocessor.get_feature_names_out(CATEGORICAL_FEATURES)
        except AttributeError:
            feature_names = preprocessor.get_feature_names(CATEGORICAL_FEATURES)

        input_categorical_df = pd.DataFrame(
            input_categorical.toarray(), columns=feature_names
        )

        # Concatenate numerical and encoded categorical features
        input_numerical = input_df[NUMERICAL_FEATURES].reset_index(drop=True)
        final_input_df = pd.concat([input_numerical, input_categorical_df], axis=1)

        # Ensure the final input has the same columns and order as the training data
        missing_cols = set(training_features) - set(final_input_df.columns)
        for c in missing_cols:
            final_input_df[c] = 0
        final_input_df = final_input_df[training_features]

        # Make a prediction
        prediction = model.predict(final_input_df)

        return jsonify(
            {"predicted_water_distributed_kiloliters": np.round(prediction[0], 2)}
        )

    except Exception as e:
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
