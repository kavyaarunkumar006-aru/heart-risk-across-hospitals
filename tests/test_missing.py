import numpy as np
import pytest

from heartrisk.data import FEATURES
from heartrisk.evaluate import train_predict
from heartrisk.missing import STRATEGY_LABELS, PatternSubmodelClassifier, make_strategy, missingness_mask
from tests.test_evaluate import toy_data


@pytest.mark.parametrize("name", list(STRATEGY_LABELS))
def test_every_strategy_predicts_with_missing_values(name):
    df = toy_data(300)
    _, p = train_predict(make_strategy(name), df.iloc[:220], df.iloc[220:])
    assert p.shape == (80,) and np.all((p >= 0) & (p <= 1))


def test_pattern_submodel_ignores_absent_inputs():
    df = toy_data(300, missing=False)
    model = PatternSubmodelClassifier().fit(df[FEATURES], df["target"])
    patient = df[FEATURES].iloc[[0]].copy()
    patient[["ca", "thal"]] = np.nan
    p1 = model.predict_proba(patient)[0, 1]
    # The only submodel fitted has no ca or thal columns at all
    (key,) = model.submodels_
    assert "ca" not in key and "thal" not in key and "age" in key
    assert 0 <= p1 <= 1


def test_pattern_submodel_falls_back_when_too_few_training_rows():
    df = toy_data(300, missing=False)
    df.loc[df.index[:280], "chol"] = np.nan  # chol almost never measured in training
    model = PatternSubmodelClassifier(min_rows=60).fit(df[FEATURES], df["target"])
    model.predict_proba(df[FEATURES].iloc[280:])  # these rows do have chol
    assert all("chol" not in k for k in model.submodels_)


def test_missingness_mask_shape():
    df = toy_data(50)
    mask = missingness_mask(df)
    assert mask.shape == (50, len(FEATURES)) and set(np.unique(mask)) <= {0, 1}
