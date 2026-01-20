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
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
DATA_DIR = os.path.join(BASE_DIR, "api_data_aadhar_biometric")

DATA_FILES = [
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_0_500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_500000_1000000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_1000000_1500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_1500000_1861108.csv"),
]

CHILD_MODEL_PATH = os.path.join(MODEL_DIR, "child_biometric_model.pkl")
ADULT_MODEL_PATH = os.path.join(MODEL_DIR, "adult_biometric_model.pkl")
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "biometric_anomaly_model.pkl")
STATE_ENCODER_PATH = os.path.join(MODEL_DIR, "state_encoder.pkl")
DISTRICT_ENCODER_PATH = os.path.join(MODEL_DIR, "district_encoder.pkl")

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
# TRENDS ANALYSIS
# -------------------------------------------------

def biometric_trends(df):
    """
    Analyze month-wise biometric trends.
    """
    trends = (
        df.groupby(['year', 'month'])[['bio_age_5_17', 'bio_age_17_plus']]
          .sum()
          .reset_index()
    )

    trends['total_biometrics'] = (
        trends['bio_age_5_17'] + trends['bio_age_17_plus']
    )

    print("\n--- BIOMETRIC TRENDS (MONTHLY) ---")
    print(trends.tail(12))

    return trends


# -------------------------------------------------
# HOTSPOT DETECTION
# -------------------------------------------------

def biometric_hotspots(df):
    """
    Identify biometric and anomaly hotspots.
    """

    # High biometric volume districts
    volume_hotspots = (
        df.groupby(['state', 'district'])['bio_total']
          .mean()
          .sort_values(ascending=False)
          .head(10)
          .reset_index()
    )

    # High anomaly districts
    anomaly_hotspots = (
        df[df['anomaly_flag'] == 'Anomaly']
        .groupby(['state', 'district'])
        .size()
        .sort_values(ascending=False)
        .head(10)
        .reset_index(name='anomaly_count')
    )

    print("\n--- BIOMETRIC VOLUME HOTSPOTS (TOP 10) ---")
    print(volume_hotspots)

    print("\n--- ANOMALY HOTSPOTS (TOP 10) ---")
    print(anomaly_hotspots)

    return volume_hotspots, anomaly_hotspots

def load_or_train_models(X_train, y_child_train, y_adult_train):
    """
    Load models if they exist, otherwise train them.
    """

    if (
        os.path.exists(CHILD_MODEL_PATH) and
        os.path.exists(ADULT_MODEL_PATH) and
        os.path.exists(ANOMALY_MODEL_PATH)
    ):
        print("\nLoading existing trained models...")

        child_model = joblib.load(CHILD_MODEL_PATH)
        adult_model = joblib.load(ADULT_MODEL_PATH)
        anomaly_model = joblib.load(ANOMALY_MODEL_PATH)

        return child_model, adult_model, anomaly_model

    print("\nTraining models from scratch...")

    child_model, adult_model = train_models(
        X_train, y_child_train, y_adult_train
    )

    return child_model, adult_model, None

# -------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------

def main():

    #print("\nChecking data files:")
    #for f in DATA_FILES:
    #    print(f, "->", os.path.exists(f))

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

        # Step 6: Load or train models
    child_model, adult_model, anomaly_model = load_or_train_models(
        X_train, y_child_train, y_adult_train
    )

    # Step 7: Evaluate models
    print("\n--- BIOMETRIC MODEL PERFORMANCE ---\n")
    evaluate_model("Child Biometric", y_child_test, child_model.predict(X_test))
    evaluate_model("Adult Biometric", y_adult_test, adult_model.predict(X_test))

    # Step 8: Anomaly detection
    if anomaly_model is None:
        anomaly_features = df[['bio_total', 'bio_ratio', 'bio_total_rolling_3']]

        anomaly_model = IsolationForest(
            n_estimators=150,
            contamination=0.05,
            random_state=RANDOM_STATE
        )

        df['anomaly_flag'] = anomaly_model.fit_predict(anomaly_features)
        anomaly_model_trained = True
    else:
        anomaly_features = df[['bio_total', 'bio_ratio', 'bio_total_rolling_3']]
        df['anomaly_flag'] = anomaly_model.predict(anomaly_features)
        anomaly_model_trained = False

    df['anomaly_flag'] = df['anomaly_flag'].map({1: 'Normal', -1: 'Anomaly'})

    print("Anomaly Summary:")
    print(df['anomaly_flag'].value_counts())

    # Step 9: Save models
    if anomaly_model_trained:
        joblib.dump(child_model, CHILD_MODEL_PATH)
        joblib.dump(adult_model, ADULT_MODEL_PATH)
        joblib.dump(anomaly_model, ANOMALY_MODEL_PATH)
        joblib.dump(state_encoder, STATE_ENCODER_PATH)
        joblib.dump(district_encoder, DISTRICT_ENCODER_PATH)
        
        print("\nModels trained and saved successfully in /models directory.")
    else:
        print("\nExisting models reused. No retraining performed.")

    # Step 10: Trend analysis
    trends_df = biometric_trends(df)

    # Step 11: Hotspot detection
    volume_hotspots, anomaly_hotspots = biometric_hotspots(df)

if __name__ == "__main__":
    main()