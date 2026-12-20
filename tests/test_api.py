"""API tests use a small model trained on toy data, so they run without the real dataset."""
import json

import joblib
import pytest
from fastapi.testclient import TestClient

from heartrisk.data import FEATURES
from heartrisk.models import FEATURE_SETS, make_model
from tests.test_evaluate import toy_data


@pytest.fixture
def client(tmp_path, monkeypatch):
    df = toy_data(300)
    joblib.dump(make_model("logistic_regression", "core").fit(df[FEATURES], df["target"]),
                tmp_path / "final_model.joblib")
    (tmp_path / "model_meta.json").write_text(json.dumps({
        "model_label": "Logistic Regression", "features": FEATURE_SETS["core"], "threshold": 0.4,
        "target_recall": 0.9, "trained_on": {"toy": 300},
        "ranges": {"age": {"min": 28, "max": 77, "median": 54}},
    }))
    monkeypatch.setenv("HEARTRISK_MODEL_DIR", str(tmp_path))
    from api import main
    main.get_model.cache_clear()
    return TestClient(main.app)


PATIENT = {"age": 58, "sex": 1, "cp": 4, "trestbps": 130, "chol": 240, "fbs": 0,
           "restecg": 0, "thalach": 130, "exang": 1, "oldpeak": 1.5}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_probability_and_flag(client):
    body = client.post("/predict", json=PATIENT).json()
    assert 0 <= body["probability"] <= 1
    assert body["flagged_for_follow_up"] == (body["probability"] >= body["threshold"])
    assert body["risk_band"] in {"lower", "moderate", "higher"}
    assert "not a diagnosis" in body["disclaimer"].lower()


def test_optional_inputs_can_be_missing(client):
    minimal = {"age": 50, "sex": 0, "cp": 3}
    assert client.post("/predict", json=minimal).status_code == 200


def test_invalid_input_is_rejected(client):
    assert client.post("/predict", json={**PATIENT, "cp": 9}).status_code == 422
    assert client.post("/predict", json={**PATIENT, "age": 5}).status_code == 422


def test_out_of_range_age_is_reported(client):
    body = client.post("/predict", json={**PATIENT, "age": 90}).json()
    assert body["out_of_range_inputs"] == ["age"]


def test_model_info(client):
    assert client.get("/model").json()["model_label"] == "Logistic Regression"
