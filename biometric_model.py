"""
Biometric Demand Prediction & Anomaly Detection
UIDAI Hackathon Project

Author: Anvesha
Purpose:
- Predict child & adult biometric update demand
- Detect abnormal biometric activity
"""
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, IsolationForest


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "api_data_aadhar_biometric")

DATA_FILES = [
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_0_500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_500000_1000000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_1000000_1500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_1500000_1861108.csv"),
]


RANDOM_STATE = 42


# -------------------------------------------------
# DATA LOADING
# -------------------------------------------------

def load_and_merge_data(files):
    """Load multiple CSV files and merge into a single DataFrame."""
    dataframes = [pd.read_csv(f) for f in files]
    df = pd.concat(dataframes, ignore_index=True)
    print(f"Data loaded successfully: {df.shape}")
    return df


# -------------------------------------------------
# DATA CLEANING
# -------------------------------------------------

def clean_data(df):
    """Clean and validate biometric data."""

    df['date'] = pd.to_datetime(
        df['date'],
        dayfirst=True,
        errors='coerce'
    )

    df = df.dropna(subset=['date'])

    df.fillna(0, inplace=True)

    df = df[
        (df['bio_age_5_17'] >= 0) &
        (df['bio_age_17_plus'] >= 0)
    ]

    return df

# -------------------------------------------------
# FEATURE ENGINEERING
# -------------------------------------------------

def engineer_features(df):
    """Create biometric and temporal features."""

    # Time features
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year

    # Biometric features
    df['bio_total'] = df['bio_age_5_17'] + df['bio_age_17_plus']
    df['bio_ratio'] = df['bio_age_17_plus'] / (df['bio_age_5_17'] + 1)

    # Rolling averages (district-wise)
    df = df.sort_values(by=['district', 'date'])
    df['bio_total_rolling_3'] = (
        df.groupby('district')['bio_total']
          .rolling(window=3, min_periods=1)
          .mean()
          .reset_index(level=0, drop=True)
    )

    return df


# -------------------------------------------------
# ENCODING
# -------------------------------------------------

def encode_locations(df):
    """Encode state and district names."""
    state_encoder = LabelEncoder()
    district_encoder = LabelEncoder()

    df['state_id'] = state_encoder.fit_transform(df['state'])
    df['district_id'] = district_encoder.fit_transform(df['district'])

    return df, state_encoder, district_encoder


# -------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------

def train_models(X_train, y_child_train, y_adult_train):
    """Train child and adult biometric prediction models."""

    child_model = RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    adult_model = RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    child_model.fit(X_train, y_child_train)
    adult_model.fit(X_train, y_adult_train)

    return child_model, adult_model


# -------------------------------------------------
# EVALUATION
# -------------------------------------------------

def evaluate_model(name, y_true, y_pred):
    """Print evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print(f"{name} MAE  : {mae:.2f}")
    print(f"{name} RMSE : {rmse:.2f}\n")


# -------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------

def main():

    print("\nChecking data files:")
    for f in DATA_FILES:
        print(f, "->", os.path.exists(f))

    # Step 1: Load data
    df = load_and_merge_data(DATA_FILES)

    # Step 2: Clean data
    df = clean_data(df)

    # Step 3: Feature engineering
    df = engineer_features(df)

    # Step 4: Encode categorical fields
    df, state_encoder, district_encoder = encode_locations(df)

    # Step 5: Prepare training data
    feature_cols = [
        'month',
        'year',
        'state_id',
        'district_id',
        'bio_ratio',
        'bio_total_rolling_3'
    ]

    X = df[feature_cols]
    y_child = df['bio_age_5_17']
    y_adult = df['bio_age_17_plus']

    split_idx = int(len(df) * 0.8)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_child_train, y_child_test = y_child.iloc[:split_idx], y_child.iloc[split_idx:]
    y_adult_train, y_adult_test = y_adult.iloc[:split_idx], y_adult.iloc[split_idx:]

    # Step 6: Train models
    child_model, adult_model = train_models(
        X_train, y_child_train, y_adult_train
    )

    # Step 7: Evaluate models
    print("\n--- BIOMETRIC MODEL PERFORMANCE ---\n")
    evaluate_model("Child Biometric", y_child_test, child_model.predict(X_test))
    evaluate_model("Adult Biometric", y_adult_test, adult_model.predict(X_test))

    # Step 8: Anomaly detection
    anomaly_features = df[['bio_total', 'bio_ratio', 'bio_total_rolling_3']]

    anomaly_model = IsolationForest(
        n_estimators=150,
        contamination=0.05,
        random_state=RANDOM_STATE
    )

    df['anomaly_flag'] = anomaly_model.fit_predict(anomaly_features)
    df['anomaly_flag'] = df['anomaly_flag'].map({1: 'Normal', -1: 'Anomaly'})

    print("Anomaly Summary:")
    print(df['anomaly_flag'].value_counts())

    # Step 9: Save models
    joblib.dump(child_model, "child_biometric_model.pkl")
    joblib.dump(adult_model, "adult_biometric_model.pkl")
    joblib.dump(anomaly_model, "biometric_anomaly_model.pkl")
    joblib.dump(state_encoder, "state_encoder.pkl")
    joblib.dump(district_encoder, "district_encoder.pkl")

    print("\nAll models saved successfully.")


if __name__ == "__main__":
    main()