"""Atelier 4 - Expose the predict() function as a REST service with FastAPI."""
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Path of the trained model saved with save_model()
MODEL_PATH = os.getenv("MODEL_PATH", "classifier.joblib")

app = FastAPI(title="Churn Prediction API", version="0.1.0")

# Load the model once, at startup
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except FileNotFoundError:
    model = None
    print(f"WARNING: model file not found at {MODEL_PATH}")


class Features(BaseModel):
    """Input schema. ADAPT these fields to the columns used to train YOUR model."""

    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.get("/")
def index():
    """Simple health check."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: Features):
    """Predict from the given features.

    Args: features: the input features (JSON object).
    Returns: dict with the model prediction.
    Raises: HTTPException if the model is missing or the prediction fails.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Check MODEL_PATH.")
    try:
        X_new = pd.DataFrame([features.model_dump()])
        prediction = int(model.predict(X_new)[0])
        if prediction == 1:
             message = "the customer is likely to leave"
        else: 
             message = "the customer is likely to stay"
        return {"prediction": prediction, "message": message}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {e}")
