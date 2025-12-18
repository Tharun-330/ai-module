from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models/risk_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models/scaler.pkl"))


app = FastAPI(title="AI CI/CD Risk Analyzer")

# Load model artifacts
#model = joblib.load("../models/risk_model.pkl")
#scaler = joblib.load("../models/scaler.pkl")

# Label mapping
risk_map = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}

# Request schema
class RiskRequest(BaseModel):
    files_changed: int
    lines_added: int
    lines_deleted: int
    commit_hour: int
    previous_build_failed: int
    build_duration: int

# Health check
@app.get("/health")
def health():
    return {"status": "ok"}

# Prediction endpoint
@app.post("/predict")
def predict_risk(data: RiskRequest):
    features = np.array([[
        data.files_changed,
        data.lines_added,
        data.lines_deleted,
        data.commit_hour,
        data.previous_build_failed,
        data.build_duration
    ]])

    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    confidence = max(model.predict_proba(features_scaled)[0])

    return {
        "risk": risk_map[prediction],
        "confidence": round(float(confidence), 2)
    }

