"""Four ways to handle tests that a hospital did not do.

All four use the same model family (logistic regression, as in Detrano et al. 1989), so any
difference between them comes from how missing values are handled, not from the algorithm.

  fill_in          Fill missing values with the training median / most common category.
  fill_in_flags    Same, plus a 0/1 "was missing" column per input (missing indicators).
  shared_inputs    Use only the 10 inputs that every hospital records (still fill the few gaps).
  pattern_submodels  Detrano's approach: for each patient, use a model fitted only on the inputs
                   that patient actually has. Nothing is filled in for the inputs that are absent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heartrisk.data import BINARY, CATEGORICAL, FEATURES, NUMERIC
from heartrisk.models import FEATURE_SETS, SEED

STRATEGY_LABELS = {
    "fill_in": "Fill in typical values",
    "fill_in_flags": "Fill in + 'was missing' flags",
    "shared_inputs": "Shared inputs only",
    "pattern_submodels": "One model per test combination (Detrano)",
}

# Detrano's "clinically relevant" combinations always include age, sex and chest pain type
REQUIRED = ["age", "sex", "cp"]


def _logistic(features: list[str], flags: bool) -> Pipeline:
    numeric = [f for f in features if f in NUMERIC + BINARY]
    categorical = [f for f in features if f in CATEGORICAL]
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=flags)),
                              ("scale", StandardScaler())]), numeric),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent", add_indicator=flags)),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ])),
        ("model", LogisticRegression(max_iter=5000, random_state=SEED)),
    ])


class PatternSubmodelClassifier(BaseEstimator, ClassifierMixin):
    """One logistic regression per pattern of available inputs (a "pattern submodel").

    For a patient with inputs S available, the model is fitted on the training patients who have
    every input in S, using only S. Submodels are cached, so each pattern is fitted once.
    If fewer than `min_rows` training patients have all of S, the input missing most often in
    training is dropped from S until enough patients remain.
    """

    def __init__(self, features: list[str] | None = None, min_rows: int = 60):
        self.features = features
        self.min_rows = min_rows

    def fit(self, X: pd.DataFrame, y):
        self.features_ = list(self.features or FEATURES)
        self.X_ = X[self.features_].reset_index(drop=True)
        self.y_ = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.missing_rate_ = self.X_.isna().mean()
        self.submodels_: dict[tuple[str, ...], Pipeline] = {}
        return self

    def _pattern_model(self, available: tuple[str, ...]) -> tuple[tuple[str, ...], Pipeline]:
        cols = list(available)
        while True:
            rows = self.X_[cols].notna().all(axis=1).to_numpy()
            enough = rows.sum() >= self.min_rows and len(np.unique(self.y_[rows])) == 2
            droppable = [c for c in cols if c not in REQUIRED]
            if enough or not droppable:
                break
            cols.remove(max(droppable, key=lambda c: self.missing_rate_[c]))
        key = tuple(cols)
        if key not in self.submodels_:
            self.submodels_[key] = clone(_logistic(cols, flags=False)).fit(self.X_.loc[rows, cols], self.y_[rows])
        return key, self.submodels_[key]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features_].reset_index(drop=True)
        p = np.empty(len(X))
        patterns = X.notna()
        for pattern, idx in patterns.groupby(list(patterns.columns)).groups.items():
            available = tuple(f for f, ok in zip(self.features_, pattern) if ok)
            key, model = self._pattern_model(available)
            p[idx] = model.predict_proba(X.loc[idx, list(key)])[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_strategy(name: str):
    if name == "fill_in":
        return _logistic(FEATURE_SETS["full"], flags=False)
    if name == "fill_in_flags":
        return _logistic(FEATURE_SETS["full"], flags=True)
    if name == "shared_inputs":
        return _logistic(FEATURE_SETS["core"], flags=False)
    if name == "pattern_submodels":
        return PatternSubmodelClassifier(FEATURES)
    raise ValueError(f"Unknown strategy: {name}")


def missingness_mask(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 table: was each input missing for each patient."""
    return df[FEATURES].isna().astype(int).add_suffix("_missing")
