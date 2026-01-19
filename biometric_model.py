import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import IsolationForest
import joblib

# -------------------------------
# 1. LOAD & MERGE DATASETS
# -------------------------------

file_paths = [
    "api_data_aadhar_biometric_0_500000.csv",
    "api_data_aadhar_biometric_500000_1000000.csv",
    "api_data_aadhar_biometric_1000000_1500000.csv",
    "api_data_aadhar_biometric_1500000_200000.csv"
]

df_list = [pd.read_csv(f) for f in file_paths]
df = pd.concat(df_list, ignore_index=True)

print("Data loaded:", df.shape)

# -------------------------------
# 2. DATA CLEANING
# -------------------------------

df['date'] = pd.to_datetime(df['date'])
df.fillna(0, inplace=True)

# Remove negative biometric values if any
df = df[(df['bio_age_5_17'] >= 0) & (df['bio_age_17_plus'] >= 0)]

# -------------------------------
# 3. FEATURE ENGINEERING (BIOMETRIC FOCUS)
# -------------------------------

# Time features
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year

# Biometric aggregates
df['bio_total'] = df['bio_age_5_17'] + df['bio_age_17_plus']
df['bio_ratio'] = df['bio_age_17_plus'] / (df['bio_age_5_17'] + 1)

# Rolling averages (district-level)
df = df.sort_values(by=['district', 'date'])

df['bio_total_rolling_3'] = (
    df.groupby('district')['bio_total']
    .rolling(window=3, min_periods=1)
    .mean()
    .reset_index(level=0, drop=True)
)

# -------------------------------
# 4. ENCODE CATEGORICAL FEATURES
# -------------------------------

state_encoder = LabelEncoder()
district_encoder = LabelEncoder()

df['state_id'] = state_encoder.fit_transform(df['state'])
df['district_id'] = district_encoder.fit_transform(df['district'])

# -------------------------------
# 5. FEATURE SET & TARGETS
# -------------------------------

features = [
    'month',
    'year',
    'state_id',
    'district_id',
    'bio_ratio',
    'bio_total_rolling_3'
]

X = df[features]

y_child = df['bio_age_5_17']        # Model A1
y_adult = df['bio_age_17_plus']     # Model A2

# Time-based split (important for forecasting)
split_index = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_child_train, y_child_test = y_child.iloc[:split_index], y_child.iloc[split_index:]
y_adult_train, y_adult_test = y_adult.iloc[:split_index], y_adult.iloc[split_index:]

# -------------------------------
# 6. TRAIN BIOMETRIC MODELS
# -------------------------------

child_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

adult_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

child_model.fit(X_train, y_child_train)
adult_model.fit(X_train, y_adult_train)

# -------------------------------
# 7. MODEL EVALUATION
# -------------------------------

child_preds = child_model.predict(X_test)
adult_preds = adult_model.predict(X_test)

print("\n--- BIOMETRIC MODEL PERFORMANCE ---")

print("Child Biometric MAE:",
      mean_absolute_error(y_child_test, child_preds))

print("Adult Biometric MAE:",
      mean_absolute_error(y_adult_test, adult_preds))

print("Child Biometric RMSE:",
      np.sqrt(mean_squared_error(y_child_test, child_preds)))

print("Adult Biometric RMSE:",
      np.sqrt(mean_squared_error(y_adult_test, adult_preds)))

# -------------------------------
# 8. ANOMALY DETECTION MODEL
# -------------------------------

anomaly_features = df[['bio_total', 'bio_ratio', 'bio_total_rolling_3']]

anomaly_model = IsolationForest(
    n_estimators=150,
    contamination=0.05,
    random_state=42
)

df['anomaly_flag'] = anomaly_model.fit_predict(anomaly_features)

# -1 = anomaly, 1 = normal
df['anomaly_flag'] = df['anomaly_flag'].map({1: 'Normal', -1: 'Anomaly'})

print("\nAnomalies detected:",
      df['anomaly_flag'].value_counts())

# -------------------------------
# 9. SAVE MODELS
# -------------------------------

joblib.dump(child_model, "child_biometric_model.pkl")
joblib.dump(adult_model, "adult_biometric_model.pkl")
joblib.dump(anomaly_model, "biometric_anomaly_model.pkl")

joblib.dump(state_encoder, "state_encoder.pkl")
joblib.dump(district_encoder, "district_encoder.pkl")

print("\nModels saved successfully.")
