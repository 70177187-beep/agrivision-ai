"""Integration regression cases with real labeled data and released ONNX weights."""
import json
import os
from pathlib import Path

import pytest

from backend.app import main
from backend.app.model import ROOT, Runtime
from backend.tests.test_api import client

DATASET = ROOT / "ml/datasets"
PLANTS = DATASET / "plantvillage/raw/color"
CLASSES = ("Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
           "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy")
MODEL = os.getenv("AGRIVISION_RELIABILITY_TEST_MODEL")

pytestmark = pytest.mark.skipif(not MODEL, reason="Set AGRIVISION_RELIABILITY_TEST_MODEL and install the documented test datasets.")

@pytest.fixture(scope="module")
def fitted():
    return Runtime(Path(MODEL))

@pytest.fixture(scope="module")
def cases():
    manifest = json.loads((DATASET / "splits.json").read_text(encoding="utf-8"))
    return {label: next(row for row in manifest["rows"] if row["split"] == "test" and row["label"] == label)
            for label in CLASSES}

def submit(client, payload):
    return client.post("/api/v1/scans", files={"image": ("leaf.jpg", payload, "image/jpeg")})

@pytest.mark.parametrize("label", CLASSES)
def test_six_held_out_label_regressions(label, client, monkeypatch, fitted, cases):
    monkeypatch.setattr(main, "runtime", lambda: fitted)
    response = submit(client, (PLANTS / cases[label]["path"]).read_bytes())
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["calibrated"]
    assert result["prediction"] and result["prediction"]["label"] == label, result
    route = "/api/v1/scans/" + result["id"]
    assert client.get(route).json()["prediction"]["label"] == label
    assert client.get(route + "/report?lang=en").content.startswith(b"%PDF")
    if label in ("Tomato___healthy", "Tomato___Early_blight"):
        explanation = client.post(route + "/grad-cam")
        assert explanation.is_success, explanation.text
        assert client.get(route + "/image?heat=true").content.startswith(b"\x89PNG")

@pytest.mark.parametrize("kind", (
    pytest.param("unsupported_crop", marks=pytest.mark.xfail(
        reason="A held-out soybean photo is accepted as healthy potato. Remove after the support gate improves.",
        raises=AssertionError, strict=True)),
    "car", "human", "blur", "screenshot", "corrupt",
))
def test_input_rejection_regressions(kind, client, monkeypatch, fitted, cases):
    monkeypatch.setattr(main, "runtime", lambda: fitted)
    leaf = (PLANTS / cases["Potato___Early_blight"]["path"]).read_bytes()
    if kind == "unsupported_crop":
        payload = sorted((PLANTS / "Soybean___healthy").glob("*.JPG"))[0].read_bytes()
    elif kind == "car":
        payload = (DATASET / "reliability-negatives/car.jpg").read_bytes()
    elif kind == "human":
        payload = (DATASET / "negative-smoke/face-astronaut.png").read_bytes()
    else:
        from ml.evaluate_reliability import synthetic_negatives
        payload = synthetic_negatives(leaf)[kind]
    response = submit(client, payload)
    if kind == "corrupt":
        assert response.status_code == 422
    else:
        assert response.status_code == 201, response.text
        result = response.json()
        assert result["status"] in {"unsupported", "uncertain"} and result["prediction"] is None, result
        route = "/api/v1/scans/" + result["id"]
        assert client.get(route + "/report?lang=ur").content.startswith(b"%PDF")
        assert client.post(route + "/grad-cam").status_code == 409

def test_previous_release_scan_can_still_generate_grad_cam(client, monkeypatch, fitted, cases):
    baseline = Runtime(ROOT / "ml/checkpoints")
    monkeypatch.setattr(main, "runtime", lambda: baseline)
    leaf = PLANTS / cases["Tomato___Early_blight"]["path"]
    scan = submit(client, leaf.read_bytes()).json()
    assert scan["model_version"] == baseline.meta["version"] and not scan["calibrated"]
    monkeypatch.setattr(main, "runtime", lambda: fitted)
    route = "/api/v1/scans/" + scan["id"]
    assert client.post(route + "/grad-cam").is_success
    assert client.get(route + "/report?lang=en").content.startswith(b"%PDF")

