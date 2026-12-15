"""Offline tests for the API (no GPU / no model download needed): `pytest api/test_api.py -q`
A fake classifier replaces the real Transformer so the logic (startup, validation, errors) is tested in seconds."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api import app as api_module  # noqa: E402


class FakeClassifier:
    id2label = api_module.DEFAULT_ID2LABEL

    def __init__(self, name, folder):
        self.name = name

    def predict(self, text):
        return [0.05, 0.85, 0.05, 0.05] if "match" in text.lower() else [0.1, 0.1, 0.1, 0.7]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    for n in ("electra", "roberta"):                       # only two of the six models exist
        (tmp_path / n).mkdir()
        (tmp_path / n / "config.json").write_text("{}")
    monkeypatch.setattr(api_module, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(api_module, "_load_one", lambda name, folder: FakeClassifier(name, folder))
    with TestClient(api_module.app) as c:                  # `with` runs the startup (lifespan) once
        yield c


def test_health_lists_loaded_models(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["loaded_models"]) == {"electra", "roberta"}
    assert "bert" in body["unavailable_models"]


def test_models_endpoint(client):
    data = {m["name"]: m["available"] for m in client.get("/models").json()}
    assert data["electra"] is True and data["bert"] is False and len(data) == 6


def test_predict_ok(client):
    r = client.post("/predict", json={"text": "Manchester United won the match", "model": "electra"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Sports" and body["confidence"] == 0.85 and body["model"] == "electra"
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6


def test_default_model_is_electra(client):
    assert client.post("/predict", json={"text": "Apple unveils a chip"}).json()["model"] == "electra"


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text_rejected(client, text):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 422
    assert "empty" in r.json()["problems"][0]["message"]


def test_too_long_text_rejected(client):
    assert client.post("/predict", json={"text": "a" * 6000}).status_code == 422


def test_missing_text_rejected(client):
    assert client.post("/predict", json={"model": "electra"}).status_code == 422


def test_unknown_model_rejected(client):
    r = client.post("/predict", json={"text": "hello", "model": "gpt5"})
    assert r.status_code == 422 and "unknown model" in r.json()["problems"][0]["message"]


def test_known_but_missing_model_is_404(client):
    r = client.post("/predict", json={"text": "hello", "model": "deberta"})
    assert r.status_code == 404
    assert set(r.json()["detail"]["available_models"]) == {"electra", "roberta"}


def test_compare_uses_all_loaded_models(client):
    r = client.post("/predict/compare", json={"text": "Big match tonight"})
    assert r.status_code == 200 and {x["model"] for x in r.json()["results"]} == {"electra", "roberta"}


def test_api_starts_without_any_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "MODELS_DIR", tmp_path)
    with TestClient(api_module.app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict/compare", json={"text": "x y"}).status_code == 503


def test_broken_model_does_not_stop_startup(tmp_path, monkeypatch):
    for n in ("electra", "bert"):
        (tmp_path / n).mkdir(); (tmp_path / n / "config.json").write_text("{}")

    def loader(name, folder):
        if name.value == "bert":
            raise RuntimeError("corrupt weights")
        return FakeClassifier(name, folder)

    monkeypatch.setattr(api_module, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(api_module, "_load_one", loader)
    with TestClient(api_module.app) as c:
        h = c.get("/health").json()
        assert h["loaded_models"] == ["electra"] and "corrupt" in h["load_errors"]["bert"]
        assert "failed to load" in c.post("/predict", json={"text": "hi there", "model": "bert"}).json()["detail"]["error"]


def test_swagger_available(client):
    assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200
