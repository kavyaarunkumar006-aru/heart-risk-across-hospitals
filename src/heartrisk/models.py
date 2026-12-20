"""Model pipelines. Every pipeline accepts missing values (NaN) and imputes them inside the
pipeline, so imputation is always learned from the training hospital(s) only."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heartrisk.data import BINARY, CATEGORICAL, NUMERIC

SEED = 42

FEATURE_SETS = {
    # All 13 inputs. ca, thal and slope come from tests many hospitals did not run.
    "full": NUMERIC + BINARY + CATEGORICAL,
    # Inputs recorded at all four hospitals (no fluoroscopy, thallium scan or ST slope)
    "core": [c for c in NUMERIC + BINARY + CATEGORICAL if c not in ("ca", "thal", "slope")],
}

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def _split(features: list[str]) -> tuple[list[str], list[str]]:
    numeric = [f for f in features if f in NUMERIC + BINARY]
    categorical = [f for f in features if f in CATEGORICAL]
    return numeric, categorical


def _preprocessor(features: list[str], scale: bool, one_hot: bool) -> ColumnTransformer:
    numeric, categorical = _split(features)
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent", add_indicator=True))]
    if one_hot:
        cat_steps.append(("onehot", OneHotEncoder(handle_unknown="ignore")))
    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical)],
        verbose_feature_names_out=True,
    )


def make_model(name: str, feature_set: str = "core") -> Pipeline:
    """Build an unfitted pipeline. `name` is a key of MODEL_LABELS."""
    features = FEATURE_SETS[feature_set]
    if name == "logistic_regression":
        return Pipeline([
            ("prep", _preprocessor(features, scale=True, one_hot=True)),
            ("model", LogisticRegression(max_iter=5000, C=1.0, random_state=SEED)),
        ])
    if name == "random_forest":
        return Pipeline([
            ("prep", _preprocessor(features, scale=False, one_hot=False)),
            ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                             random_state=SEED, n_jobs=-1)),
        ])
    if name == "gradient_boosting":
        # Handles missing values natively; still routed through the same column selection
        _, categorical = _split(features)
        return Pipeline([
            ("prep", ColumnTransformer([("all", "passthrough", features)], verbose_feature_names_out=False)),
            ("model", HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                categorical_features=[features.index(c) for c in categorical], random_state=SEED)),
        ])
    raise ValueError(f"Unknown model: {name}")
