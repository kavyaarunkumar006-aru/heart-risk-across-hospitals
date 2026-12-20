"""Load the final model and turn one patient's inputs into an estimate.

Shared by the Streamlit app and the FastAPI service so both give identical answers.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from heartrisk.data import FEATURES

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

DISCLAIMER = ("Research and education only. Not a medical device and not a diagnosis. "
              "Anyone worried about their heart should see a doctor.")


@dataclass
class Estimate:
    probability: float
    band: str            # "lower" | "moderate" | "higher"
    flagged: bool        # probability at or above the screening threshold
    threshold: float
    out_of_range: list[str]


class RiskModel:
    def __init__(self, model_dir: str | Path | None = None):
        model_dir = Path(model_dir or os.environ.get("HEARTRISK_MODEL_DIR", DEFAULT_MODEL_DIR))
        self.pipeline = joblib.load(model_dir / "final_model.joblib")
        self.meta = json.loads((model_dir / "model_meta.json").read_text())
        self.threshold = float(self.meta["threshold"])

    @staticmethod
    def to_frame(patient: dict) -> pd.DataFrame:
        """Inputs not given (e.g. ca, thal, slope) become missing values."""
        row = {f: patient.get(f, np.nan) for f in FEATURES}
        return pd.DataFrame([row], columns=FEATURES).astype(float)

    def predict(self, patient: dict) -> Estimate:
        p = float(self.pipeline.predict_proba(self.to_frame(patient))[0, 1])
        band = "lower" if p < 0.30 else "moderate" if p < 0.60 else "higher"
        ranges = self.meta.get("ranges", {})
        outside = [f for f, r in ranges.items()
                   if patient.get(f) is not None and not r["min"] <= patient[f] <= r["max"]]
        return Estimate(probability=p, band=band, flagged=p >= self.threshold,
                        threshold=self.threshold, out_of_range=outside)
