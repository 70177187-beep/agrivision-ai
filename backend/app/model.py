import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / os.getenv("AGRIVISION_MODEL", "ml/checkpoints")

class ModelUnavailable(Exception):
    pass

def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def decode(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose an image up to 8 MB.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"} or getattr(source, "n_frames", 1) != 1:
                raise ValueError("Choose a single JPEG, PNG or WEBP image.")
            if min(source.size) < 96 or source.width * source.height > MAX_PIXELS:
                raise ValueError("Image must be at least 96 × 96 and at most 16 megapixels.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("Image could not be decoded.") from exc

def sanitize(image: Image.Image) -> tuple[Image.Image, bytes]:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=93)
    with Image.open(buffer) as derivative:
        return derivative.convert("RGB"), buffer.getvalue()

def framed_image(gray: np.ndarray) -> bool:
    # Look for long, axis-aligned boundaries beside a largely flat outer band.
    for pixels in (gray, gray.T):
        for side in (pixels, pixels[::-1]):
            edge = np.abs(np.diff(side.astype(np.int16), axis=0))
            start, end = round(len(side) * 0.07), round(len(side) * 0.32)
            for row in np.flatnonzero((edge[start:end] > 24).mean(axis=1) >= 0.80) + start:
                if (edge[:max(1, row-2)] > 20).mean() < 0.035:
                    return True
    return False

def quality(image: Image.Image) -> list[str]:
    small = image.copy()
    small.thumbnail((384, 384))
    rgb = np.asarray(small)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    warnings = []
    if gray.mean() < 40:
        warnings.append("dark")
    if np.mean(gray > 245) > 0.7:
        warnings.append("bright")
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 35:
        warnings.append("blur")
    if framed_image(gray):
        warnings.append("framed_image")
    green = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 100) & (hsv[:, :, 1] >= 45)
    if green.mean() < 0.04:
        warnings.append("leaf_signal")
    else:
        mask = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        if len(contours) >= 2 and cv2.contourArea(contours[1]) >= 0.075 * green.size:
            x1, y1, w1, h1 = cv2.boundingRect(contours[0])
            x2, y2, w2, h2 = cv2.boundingRect(contours[1])
            horizontal_gap = max(x2 - x1 - w1, x1 - x2 - w2)
            vertical_gap = max(y2 - y1 - h1, y1 - y2 - h2)
            if horizontal_gap >= 0.12 * small.width or vertical_gap >= 0.12 * small.height:
                warnings.append("multiple_regions")
    return warnings

def read_metadata(directory: Path) -> dict:
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if meta["architecture"] != "mobilenet_v3_small" or meta["input_size"] != 224:
        raise ValueError("Unsupported model architecture or input dimensions.")
    labels = meta["labels"]
    if (not isinstance(labels, list) or len(labels) < 2
        or any(not isinstance(label, str) or not re.fullmatch(r"[\w(),.-]+___[\w(),.-]+", label) for label in labels)
        or len(set(labels)) != len(labels)):
        raise ValueError("Invalid class mapping.")
    for name in ("mean", "std"):
        values = np.asarray(meta[name], dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all() or (name == "std" and (values <= 0).any()):
            raise ValueError("Invalid normalization.")
    if not isinstance(meta["version"], str) or not meta["version"].strip():
        raise ValueError("Model version is required.")
    for name in ("threshold", "margin"):
        if not 0 <= float(meta[name]) <= 1:
            raise ValueError("Invalid uncertainty configuration.")
    if "reliability" in meta:
        settings = meta["reliability"]
        prototypes = np.asarray(settings["prototypes"], dtype=np.float32)
        if (prototypes.ndim != 2 or prototypes.shape[1] != 576 or not len(prototypes)
            or not np.isfinite(prototypes).all()
            or not np.allclose(np.linalg.norm(prototypes, axis=1), 1, atol=0.001)):
            raise ValueError("Invalid input validation prototypes.")
        if (not 0.05 <= float(settings["temperature"]) <= 20
            or not 0 <= float(settings["entropy_max"]) <= 1
            or not 0 <= float(settings["distance_max"]) <= 2):
            raise ValueError("Invalid reliability settings.")
        if "support_classifier" in settings:
            head = settings["support_classifier"]
            weights = np.asarray(head["weights"], dtype=np.float32)
            if (weights.shape != (576,) or not np.isfinite(weights).all()
                or not np.isfinite(head["intercept"]) or not 0 <= head["minimum"] <= 1):
                raise ValueError("Invalid trained support classifier.")
    for name in ("model.onnx", "model.pt"):
        if not re.fullmatch(r"[a-f0-9]{64}", meta["sha256"][name]):
            raise ValueError("Invalid checksum.")
    return meta

def preprocess(image: Image.Image, meta: dict) -> np.ndarray:
    pixels = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    pixels = (pixels - np.asarray(meta["mean"], dtype=np.float32)) / np.asarray(meta["std"], dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])

def describe(label: str) -> dict:
    crop, disease = label.split("___")
    return {"label": label, "crop": crop.replace("_", " "), "disease": disease.replace("_", " "),
            "status": "healthy" if disease.lower() == "healthy" else "diseased"}

def confidence_scores(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    shifted = (logits - logits.max(axis=-1, keepdims=True)) / temperature
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)

def feature_distance(embedding: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    unit = embedding / np.maximum(np.linalg.norm(embedding, axis=-1, keepdims=True), 1e-12)
    return np.clip(1 - (unit @ prototypes.T).max(axis=-1), 0, 2)

def support_probability(embedding: np.ndarray, weights: np.ndarray, intercept: float) -> np.ndarray:
    unit = embedding / np.maximum(np.linalg.norm(embedding, axis=-1, keepdims=True), 1e-12)
    return 1 / (1 + np.exp(-np.clip(unit @ weights + intercept, -60, 60)))

def classify(logits: np.ndarray, meta: dict, warnings: list[str],
             hint: str = "", threshold: float | None = None, distance: float | None = None,
             support: float | None = None) -> dict:
    if logits.shape != (len(meta["labels"]),) or not np.isfinite(logits).all():
        raise ModelUnavailable("Unexpected model output.")
    settings = meta.get("reliability")
    calibrated = settings is not None
    scores = confidence_scores(logits, settings["temperature"] if calibrated else 1.0)
    top = np.argsort(-scores, kind="stable")[:3]
    candidates = [dict(describe(meta["labels"][i]), confidence=float(scores[i])) for i in top]
    best = candidates[0]
    reasons = list(warnings)
    if calibrated and distance is None:
        raise ModelUnavailable("The input validation result is missing.")
    if calibrated and distance > settings["distance_max"]:
        reasons.append("outside_distribution")
    head = settings.get("support_classifier") if calibrated else None
    if head and support is None:
        raise ModelUnavailable("The trained support classification result is missing.")
    if head and support < head["minimum"] and "outside_distribution" not in reasons:
        reasons.append("outside_distribution")
    blocked = any(reason in reasons for reason in ("blur", "leaf_signal", "framed_image", "outside_distribution", "dark", "bright"))
    if blocked:
        return {"status": "unsupported", "prediction": None, "candidates": [], "warnings": reasons,
                "model_version": meta["version"], "calibrated": calibrated}
    floor = float(meta["threshold"])
    if threshold is not None:
        floor = max(floor, threshold) if calibrated else threshold
    if best["confidence"] < floor:
        reasons.append("confidence")
    if float(scores[top[0]] - scores[top[1]]) < float(meta["margin"]):
        reasons.append("margin")
    entropy = -np.sum(scores * np.log(np.maximum(scores, 1e-30))) / np.log(len(scores))
    if calibrated and entropy > settings["entropy_max"]:
        reasons.append("entropy")
    if hint and hint.casefold() != best["crop"].casefold():
        reasons.append("hint")
    return {"status": "uncertain" if reasons else best["status"],
            "prediction": None if reasons else best, "candidates": candidates,
            "warnings": reasons, "model_version": meta["version"], "calibrated": calibrated}

class Runtime:
    def __init__(self, directory: Path):
        import onnxruntime as ort

        self.directory = directory
        self.meta = read_metadata(directory)
        path = directory / "model.onnx"
        self.fingerprint = digest(path)
        if self.fingerprint != self.meta["sha256"]["model.onnx"]:
            raise ValueError("ONNX checksum mismatch.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(12, int(os.getenv("AGRIVISION_THREADS", "4"))))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape[1:] != [3, 224, 224]:
            raise ValueError("Unexpected ONNX input shape.")
        self.input_name = inputs[0].name
        settings = self.meta.get("reliability")
        self.prototypes = np.asarray(settings["prototypes"], dtype=np.float32) if settings else None
        self.support_head = settings.get("support_classifier") if settings else None
        self.support_weights = np.asarray(self.support_head["weights"], dtype=np.float32) if self.support_head else None
        self.infer(np.zeros((1, 3, 224, 224), dtype=np.float32))
        self.explain_lock = threading.Lock()
        self.cache_lock = threading.Lock()
        self.cache: OrderedDict[bytes, tuple[np.ndarray, float | None, float | None]] = OrderedDict()
        self.torch_model = None

    def infer(self, tensor: np.ndarray) -> tuple[np.ndarray, float | None, float | None]:
        outputs = self.session.run(None, {self.input_name: tensor})
        result = outputs[0]
        if result.shape != (1, len(self.meta["labels"])) or not np.isfinite(result).all():
            raise ValueError("ONNX output does not match the class mapping.")
        if self.prototypes is None:
            return result[0], None, None
        if len(outputs) != 2 or outputs[1].shape != (1, 576) or not np.isfinite(outputs[1]).all():
            raise ValueError("Unexpected ONNX validation embedding.")
        embedding = outputs[1][0]
        support = None if self.support_head is None else float(support_probability(
            embedding, self.support_weights, self.support_head["intercept"]))
        return result[0], float(feature_distance(embedding, self.prototypes)), support

    def logits(self, tensor: np.ndarray) -> np.ndarray:
        return self.infer(tensor)[0]

    def cached_inference(self, tensor: bytes) -> tuple[np.ndarray, float | None, float | None]:
        key = hashlib.sha256(tensor).digest()
        with self.cache_lock:
            existing = self.cache.get(key)
            if existing is not None:
                self.cache.move_to_end(key)
                return existing
        result = self.infer(np.frombuffer(tensor, dtype=np.float32).reshape(1, 3, 224, 224))
        with self.cache_lock:
            self.cache[key] = result
            self.cache.move_to_end(key)
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
        return result

    def cached_logits(self, tensor: bytes) -> np.ndarray:
        return self.cached_inference(tensor)[0]

    def explain(self, image: Image.Image, index: int) -> Image.Image:
        import torch
        from torchvision.models import mobilenet_v3_small

        with self.explain_lock, torch.enable_grad():
            if self.torch_model is None:
                path = self.directory / "model.pt"
                if digest(path) != self.meta["sha256"]["model.pt"]:
                    raise ModelUnavailable("Explanation checkpoint checksum mismatch.")
                torch.set_num_threads(max(1, min(12, int(os.getenv("AGRIVISION_THREADS", "4")))))
                model = mobilenet_v3_small(num_classes=len(self.meta["labels"]))
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                self.torch_model = model.eval()
            tensor = preprocess(image, self.meta)
            features = self.torch_model.features(torch.from_numpy(tensor))
            logits = self.torch_model.classifier(self.torch_model.avgpool(features).flatten(1))
            if not np.allclose(logits.detach().numpy()[0], self.logits(tensor), atol=2e-3, rtol=2e-3):
                raise ModelUnavailable("Explanation checkpoint does not match ONNX model.")
            gradients, = torch.autograd.grad(logits[0, index], features)
            cam = (features * gradients.mean(dim=(2, 3), keepdim=True)).sum(dim=1).relu()[0]
            peak = cam.max().item()
            if peak <= 0 or not np.isfinite(peak):
                raise ModelUnavailable("No positive Grad-CAM signal for this prediction.")
            heat = np.uint8(255 * cam.detach().numpy() / peak)
            colors = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
            return Image.fromarray(colors).resize(image.size, Image.Resampling.BILINEAR)

_runtime = None
_load_lock = threading.Lock()

def runtime() -> Runtime:
    global _runtime
    with _load_lock:
        try:
            signature = tuple((MODEL_DIR / name).stat().st_mtime_ns for name in ("metadata.json", "model.onnx"))
            if _runtime is None or _runtime[0] != signature:
                _runtime = (signature, Runtime(MODEL_DIR))
            return _runtime[1]
        except Exception as exc:
            raise ModelUnavailable("Install a valid metadata.json and model.onnx to run analysis.") from exc

