import numpy as np
import pandas as pd
import pytest

from heartrisk.data import FEATURES
from heartrisk.evaluate import (
    bootstrap_ci,
    metrics_at,
    recalibrate_intercept,
    threshold_for_recall,
    train_predict,
)
from heartrisk.models import MODEL_LABELS, make_model


def toy_data(n=200, seed=0, missing=True):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({
        "age": rng.normal(55, 9, n), "sex": rng.integers(0, 2, n), "cp": rng.integers(1, 5, n),
        "trestbps": rng.normal(130, 15, n), "chol": rng.normal(240, 40, n), "fbs": rng.integers(0, 2, n),
        "restecg": rng.integers(0, 3, n), "thalach": rng.normal(150, 20, n) - 20 * y,
        "exang": y, "oldpeak": rng.gamma(1, 1, n) + y, "slope": rng.integers(1, 4, n),
        "ca": rng.integers(0, 4, n).astype(float), "thal": rng.choice([3.0, 6.0, 7.0], n),
    })
    if missing:
        df.loc[df.sample(frac=0.3, random_state=1).index, ["ca", "thal", "chol"]] = np.nan
    df["target"] = y
    return df


def test_metrics_counts():
    m = metrics_at([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert (m["missed"], m["false_alarms"]) == (1, 1)
    assert m["recall"] == 0.5 and m["specificity"] == 0.5


@pytest.mark.parametrize("name", list(MODEL_LABELS))
@pytest.mark.parametrize("feature_set", ["core", "full"])
def test_every_model_handles_missing_values(name, feature_set):
    df = toy_data()
    _, p = train_predict(make_model(name, feature_set), df.iloc[:150], df.iloc[150:])
    assert p.shape == (50,) and np.all((p >= 0) & (p <= 1))


def test_core_set_ignores_scan_columns():
    df = toy_data()
    model = make_model("logistic_regression", "core").fit(df[FEATURES], df["target"])
    a = model.predict_proba(df[FEATURES].iloc[:5])[:, 1]
    changed = df[FEATURES].iloc[:5].assign(ca=3.0, thal=7.0, slope=3)
    assert np.allclose(a, model.predict_proba(changed)[:, 1])


def test_recalibration_hits_target_rate_and_keeps_ranking():
    p = np.array([0.1, 0.2, 0.4, 0.7])
    q = recalibrate_intercept(p, 0.8)
    assert abs(q.mean() - 0.8) < 1e-3
    assert (np.argsort(q) == np.argsort(p)).all()


def test_threshold_for_recall_meets_target():
    y = np.array([0, 0, 1, 1, 1, 0, 1])
    p = np.array([0.1, 0.3, 0.35, 0.6, 0.8, 0.5, 0.2])
    t = threshold_for_recall(y, p, 0.75)
    assert metrics_at(y, p, t)["recall"] >= 0.75


def test_bootstrap_interval_contains_point_estimate():
    df = toy_data(missing=False)
    y, p = df["target"].values, np.clip(df["exang"] * 0.6 + 0.2, 0, 1)
    lo, hi = bootstrap_ci(y, p, n_boot=200)
    assert lo <= metrics_at(y, p)["auc"] <= hi
