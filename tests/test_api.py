"""End-to-end tests for the Iris prediction API."""
from fastapi.testclient import TestClient


SETOSA_SAMPLE = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}

VIRGINICA_SAMPLE = {
    "sepal_length": 6.3,
    "sepal_width": 3.3,
    "petal_length": 6.0,
    "petal_width": 2.5,
}


def test_root(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "Iris ML Prediction API"
    assert "/predict" in body["endpoints"]


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info(client: TestClient) -> None:
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["n_features"] == 4
    assert set(body["target_names"]) == {"setosa", "versicolor", "virginica"}


def test_predict_setosa(client: TestClient) -> None:
    r = client.post("/predict", json=SETOSA_SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == "setosa"
    assert 0 <= body["predicted_class_index"] <= 2
    probs = body["probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["setosa"] > 0.5


def test_predict_virginica(client: TestClient) -> None:
    r = client.post("/predict", json=VIRGINICA_SAMPLE)
    assert r.status_code == 200
    assert r.json()["predicted_class"] == "virginica"


def test_predict_batch(client: TestClient) -> None:
    r = client.post(
        "/predict/batch",
        json={"samples": [SETOSA_SAMPLE, VIRGINICA_SAMPLE]},
    )
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    assert preds[0]["predicted_class"] == "setosa"
    assert preds[1]["predicted_class"] == "virginica"


def test_predict_missing_field(client: TestClient) -> None:
    bad = dict(SETOSA_SAMPLE)
    bad.pop("petal_width")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"


def test_predict_negative_value(client: TestClient) -> None:
    bad = dict(SETOSA_SAMPLE, sepal_length=-1.0)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"


def test_predict_extra_field_rejected(client: TestClient) -> None:
    bad = dict(SETOSA_SAMPLE, unexpected="oops")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_wrong_type(client: TestClient) -> None:
    bad = dict(SETOSA_SAMPLE, sepal_length="not-a-number")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_batch_empty(client: TestClient) -> None:
    r = client.post("/predict/batch", json={"samples": []})
    assert r.status_code == 422
