"""Model serving API.

    uvicorn churn.serve:app --port 8000
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import FEATURES

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
YesNo = Literal["Yes", "No"]

app = FastAPI(title="Churn Prediction API", version="1.0.0")


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                           "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    threshold: float
    model_version: str


@lru_cache
def load_model():
    path = MODEL_DIR / "model.joblib"
    if not path.exists():
        raise HTTPException(503, "Model not trained yet. Run `python -m churn.train`.")
    return joblib.load(path), json.loads((MODEL_DIR / "metadata.json").read_text())


@app.get("/health")
def health() -> dict:
    try:
        _, meta = load_model()
        return {"status": "ok", "model": meta["model_name"], "version": meta["version"]}
    except HTTPException:
        return {"status": "no-model"}


@app.post("/predict", response_model=list[Prediction])
def predict(customers: list[Customer]) -> list[Prediction]:
    if not customers:
        raise HTTPException(422, "Send at least one customer")
    model, meta = load_model()
    X = pd.DataFrame([c.model_dump() for c in customers])[FEATURES]
    proba = model.predict_proba(X)[:, 1]
    t = meta["threshold"]
    return [Prediction(churn_probability=round(float(p), 4), will_churn=bool(p >= t), threshold=t,
                       model_version=meta["version"]) for p in proba]
