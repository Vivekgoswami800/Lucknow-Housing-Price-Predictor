import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

# ================= BASE DIR =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "lucknow_housing.csv")
MODEL_PATH = os.path.join(BASE_DIR, "housing_model.pkl")

print("📂 Loading Lucknow housing data...")
df = pd.read_csv(DATA_PATH)

# Target
y = df["price_lakh"]

# Features
X = df.drop("price_lakh", axis=1)

# One-hot encoding
X = pd.get_dummies(X, drop_first=True)

print("🤖 Training Random Forest model...")
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

joblib.dump(model, MODEL_PATH)

print("✅ Model trained & saved at:", MODEL_PATH)
