import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

print("Loading dataset...")

df = pd.read_csv("crop_yield.csv")

df = df.dropna()

encoders = {}
for col in ["Crop", "Season", "State"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df[[
    "Crop",
    "Crop_Year",
    "Season",
    "State",
    "Area",
    "Production",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide"
]]

y = df["Yield"]

X["Area"] = np.log1p(X["Area"])
X["Production"] = np.log1p(X["Production"])
X["Fertilizer"] = np.log1p(X["Fertilizer"])
X["Pesticide"] = np.log1p(X["Pesticide"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200)
model.fit(X_train, y_train)

print("Model trained!")

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/yield_model.pkl")
joblib.dump(encoders, "model/yield_encoders.pkl")
joblib.dump(scaler, "model/yield_scaler.pkl")

print("Saved successfully.")
