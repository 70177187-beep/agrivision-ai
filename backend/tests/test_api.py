from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app import main
from backend.app.db import Base
from backend.app.model import ModelUnavailable, classify, decode, preprocess, quality, read_metadata

META = {"labels": ["Tomato___Early_blight", "Tomato___healthy", "Potato___healthy"],
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "threshold": 0.7, "margin": 0.15, "version": "test-double"}

def image_bytes():
    rng = np.random.default_rng(42)
    pixels = rng.integers(25, 100, (130, 135, 3), dtype=np.uint8)
    pixels[:, :, 1] += 110
    file = BytesIO()
    Image.fromarray(pixels).save(file, format="PNG")
    return file.getvalue()

@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine("sqlite:///" + (tmp_path / "test.sqlite").as_posix())
    maker = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(main, "STORAGE", tmp_path)
    monkeypatch.setattr(main, "engine", engine)
    def isolated_session():
        with maker() as db:
            yield db
    main.app.dependency_overrides[main.session] = isolated_session
    try:
        with TestClient(main.app) as client:
            yield client
    finally:
        main.app.dependency_overrides.clear()
        engine.dispose()

def upload(client):
    return client.post("/api/v1/scans", files={"image": ("leaf.png", image_bytes(), "image/png")},
                       data={"field": "Field A", "notes": "Example note"})

def test_decode_preprocess_and_quality():
    assert preprocess(decode(image_bytes()), META).shape == (1, 3, 224, 224)
    assert {"dark", "blur", "leaf_signal"} <= set(quality(Image.new("RGB", (120, 120))))
    with pytest.raises(ValueError):
        decode(b"broken")
    with pytest.raises(FileNotFoundError):
        read_metadata(Path("missing-model-for-test"))

def test_uncertainty_behavior():
    accepted = classify(np.array([3.0, 1.0, 0.0]), META, [])
    assert accepted["status"] == "diseased"
    ambiguous = classify(np.array([1.0, 1.0, 0.0]), META, [])
    assert ambiguous["prediction"] is None and "margin" in ambiguous["warnings"]
    assert classify(np.array([3.0, 1.0, 0.0]), META, [], "Potato")["status"] == "uncertain"

def test_reliability_gate_abstains_even_when_logits_are_confident():
    meta = dict(META, reliability={"temperature": 2.0, "distance_max": 0.3, "entropy_max": 0.5})
    logits = np.array([50.0, 1.0, 0.0])
    result = classify(logits, meta, [], threshold=0, distance=0.6)
    assert result["status"] == "unsupported"
    assert result["calibrated"] and not result["prediction"] and not result["candidates"]
    assert result["warnings"] == ["outside_distribution"]
    result = classify(np.array([2.0, 1.0, 0.0]), meta, [], threshold=0, distance=0.1)
    assert result["status"] == "uncertain" and "entropy" in result["warnings"]

def test_hosted_workspace_requires_session(client, monkeypatch):
    key = "test-only-access-password"
    monkeypatch.setenv("AGRIVISION_ACCESS_KEY", key)
    url = "https://testserver/api/v1"
    assert client.get(url + "/health").status_code == 200
    assert client.get(url + "/scans").status_code == 401
    assert client.post(url + "/access", json={"password": "invalid"}).status_code == 401
    granted = client.post(url + "/access", json={"password": key})
    assert granted.status_code == 204
    assert "HttpOnly" in granted.headers["set-cookie"] and "Secure" in granted.headers["set-cookie"]
    assert client.get(url + "/scans").json() == []
    assert client.get(url + "/scans", cookies={"agrivision_access": "999999999999.invalid"}).status_code == 401

def test_missing_model_and_invalid_upload(client, monkeypatch):
    def unavailable():
        raise ModelUnavailable("missing weights")
    monkeypatch.setattr(main, "runtime", unavailable)
    assert client.get("/api/v1/model/readiness").json() == {"ready": False}
    assert upload(client).status_code == 503
    assert client.post("/api/v1/scans", files={"image": ("bad.png", b"broken", "image/png")}).status_code == 422
    assert client.patch("/api/v1/settings", json={}, headers={"Origin": "https://example.org"}).status_code == 403

def test_mocked_scan_lifecycle_and_pdf(client, monkeypatch):
    class TestRuntime:
        meta = META
        fingerprint = "fixture"
        def cached_logits(self, _):
            return np.array([3.0, 1.0, 0.0])
    monkeypatch.setattr(main, "runtime", TestRuntime)
    created = upload(client)
    assert created.status_code == 201, created.text
    data = created.json()
    assert data["status"] == "diseased" and len(data["candidates"]) == 3
    route = "/api/v1/scans/" + data["id"]
    assert client.get(route + "/image").headers["content-type"] == "image/jpeg"
    assert client.patch(route, json={"name": "Updated name"}).json()["name"] == "Updated name"
    assert len(client.get("/api/v1/scans?q=updated&status=diseased").json()) == 1
    assert client.get("/api/v1/analytics?field=Field%20A").json()["total"] == 1
    assert client.post(route + "/feedback", json={"correction": "Tomato healthy"}).status_code == 201
    assert client.get(route + "/report?lang=ur").content.startswith(b"%PDF")
    assert client.delete(route).status_code == 204
    assert client.get(route).status_code == 404
    assert client.get("/api/v1/analytics").json()["total"] == 0

def test_unsupported_scan_history_pdf_and_explanation(client, monkeypatch):
    class TestRuntime:
        meta = dict(META, reliability={"temperature": 1.5, "distance_max": 0.3, "entropy_max": 0.5})
        fingerprint = "fixture"
        def cached_inference(self, _):
            return np.array([40.0, 1.0, 0.0]), 0.9, None
    monkeypatch.setattr(main, "runtime", TestRuntime)
    data = upload(client).json()
    assert data["status"] == "unsupported" and data["candidates"] == []
    route = "/api/v1/scans/" + data["id"]
    assert client.get("/api/v1/scans?status=unsupported").json()[0]["id"] == data["id"]
    assert client.get(route + "/knowledge").json() == {"knowledge": None}
    assert client.post(route + "/grad-cam").status_code == 409
    assert client.get(route + "/report?lang=ur").content.startswith(b"%PDF")
    assert client.get("/api/v1/analytics").json()["confidence"] == {}

def test_language_and_curated_assistant(client):
    assert client.patch("/api/v1/settings", json={"language": "ur", "theme": "dark"}).json()["language"] == "ur"
    result = client.post("/api/v1/assistant", json={"language": "ur", "question": "Early blight ki alamat?"}).json()
    assert "daagh" in result["text"] and result["sources"]

