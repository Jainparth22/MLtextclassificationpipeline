import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tiny_model, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", tiny_model)
    import app
    importlib.reload(app)
    with TestClient(app.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_shape_and_probabilities(client):
    r = client.post("/predict", json={"comment": "kill you idiot scum"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in (0, 1, 2, 3)
    assert abs(sum(body["probabilities"].values()) - 1) < 0.01


def test_batch_and_limits(client):
    ok = client.post("/predict/batch", json=[{"comment": "nice great"}, {"comment": "stupid hate"}])
    assert ok.status_code == 200 and len(ok.json()) == 2
    assert client.post("/predict/batch", json=[]).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_info_endpoint_exists(client):
    assert client.get("/info").status_code == 200


@pytest.mark.parametrize("field", ["upvote", "downvote", "if_1", "if_2", "emoticon_1"])
def test_negative_counts_are_rejected_not_crashed(client, field):
    assert client.post("/predict", json={"comment": "hi", field: -1}).status_code == 422


def test_batch_with_different_time_zones(client):
    r = client.post("/predict/batch", json=[
        {"comment": "a", "created_date": "2020-01-01T10:00:00+05:30"},
        {"comment": "b", "created_date": "2020-01-01 04:30:00.000000+00:00"},
        {"comment": "c", "created_date": "not a date"},
        {"comment": "d"},
    ])
    assert r.status_code == 200 and len(r.json()) == 4


def test_time_features_are_read_in_utc():
    import pandas as pd
    from toxic_pipeline import _structured

    out = _structured(pd.DataFrame({"comment": ["a", "b", "c"], "created_date": [
        "2020-03-01 02:00:00+05:30", "2020-02-29 20:30:00+00:00", "2020-02-29T20:30:00"]}))
    assert out[["hour", "day_of_week", "month"]].values.tolist() == [[20, 5, 2]] * 3
