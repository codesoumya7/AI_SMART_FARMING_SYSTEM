import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

def train_yield_model():
    df = pd.read_csv("crop_yield.csv").dropna()

    # Log transform skewed numeric features
    for col in ["Area", "Production", "Fertilizer", "Pesticide"]:
        df[col] = np.log1p(df[col])

    encoders = {}
    for col in ["Crop", "Season", "State"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df.drop("Yield", axis=1)
    y = df["Yield"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/yield_model.pkl")
    joblib.dump(encoders, "models/yield_encoders.pkl")
    joblib.dump(scaler, "models/yield_scaler.pkl")

    return "Yield model retrained correctly!"
