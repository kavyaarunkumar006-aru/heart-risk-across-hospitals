"""FastAPI service for the final model.

Run:   uvicorn api.main:app --reload
Docs:  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from heartrisk.predict import DISCLAIMER, RiskModel

app = FastAPI(
    title="Heart risk across hospitals",
    version="1.0.0",
    description="Estimates the probability of coronary heart disease from 10 routine measurements. "
                + DISCLAIMER,
)


@lru_cache
def get_model() -> RiskModel:
    return RiskModel()


class Patient(BaseModel):
    """The 10 inputs recorded at all four hospitals."""
    age: float = Field(..., ge=18, le=100, description="Age in years", examples=[58])
    sex: Literal[0, 1] = Field(..., description="0 = female, 1 = male", examples=[1])
    cp: Literal[1, 2, 3, 4] = Field(
        ..., description="Chest pain: 1 typical angina, 2 atypical angina, 3 non-anginal, 4 none", examples=[4])
    trestbps: float | None = Field(None, ge=60, le=250, description="Resting blood pressure, mm Hg",
                                   examples=[130])
    chol: float | None = Field(None, ge=80, le=700, description="Serum cholesterol, mg/dL; null if unknown",
                               examples=[240])
    fbs: Literal[0, 1] | None = Field(None, description="Fasting blood sugar > 120 mg/dL", examples=[0])
    restecg: Literal[0, 1, 2] | None = Field(
        None, description="Resting ECG: 0 normal, 1 ST-T abnormality, 2 LV hypertrophy", examples=[0])
    thalach: float | None = Field(None, ge=50, le=230, description="Maximum heart rate reached, bpm",
                                  examples=[130])
    exang: Literal[0, 1] | None = Field(None, description="Chest pain during exercise", examples=[1])
    oldpeak: float | None = Field(None, ge=-3, le=8, description="ST depression during exercise, mm",
                                  examples=[1.5])


class Prediction(BaseModel):
    probability: float = Field(..., description="Estimated probability of heart disease (0 to 1)")
    risk_band: Literal["lower", "moderate", "higher"]
    flagged_for_follow_up: bool = Field(..., description="Probability at or above the screening threshold")
    threshold: float
    out_of_range_inputs: list[str]
    model: str
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model_info() -> dict:
    meta = get_model().meta
    return {k: meta[k] for k in ("model_label", "features", "threshold", "target_recall", "trained_on")}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient) -> Prediction:
    model = get_model()
    est = model.predict(patient.model_dump(exclude_none=True))
    return Prediction(
        probability=round(est.probability, 4), risk_band=est.band, flagged_for_follow_up=est.flagged,
        threshold=round(est.threshold, 4), out_of_range_inputs=est.out_of_range,
        model=model.meta["model_label"],
    )
