"""Measure the deployed ONNX path on held-out labeled and unsupported inputs."""
import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.metrics import classification_report, confusion_matrix

from backend.app.model import Runtime, classify, confidence_scores, decode, preprocess, quality, sanitize
from .evaluate import field_rows

UNSUPPORTED_CROPS = ("Apple___healthy", "Grape___healthy", "Pepper,_bell___healthy", "Soybean___healthy")

def measure_latency(values):
    return {"mean_ms": float(np.mean(values)), "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)), "p99_ms": float(np.percentile(values, 99))}

def analyze(model, data):
    image, _ = sanitize(decode(data))
    signal = quality(image)
    start = perf_counter()
    logits, distance, support = model.infer(preprocess(image, model.meta))
    elapsed = (perf_counter() - start) * 1000
    return classify(logits, model.meta, signal, distance=distance, support=support), logits, elapsed

def calibration(scores, targets):
    top = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    bins = np.array_split(np.argsort(confidence), min(10, len(targets)))
    error = sum(len(batch) / len(targets) * abs((top[batch] == targets[batch]).mean() - confidence[batch].mean())
                for batch in bins)
    probabilities = scores[np.arange(len(targets)), targets]
    return {"ece_equal_frequency": float(error), "nll": float(-np.log(np.maximum(probabilities, 1e-30)).mean())}

def summarize(model, root, rows, baseline):
    names = model.meta["labels"]
    targets, logits, decisions, times = [], [], [], []
    per_class, cases, statuses = {name: Counter() for name in names}, {}, Counter()
    parity_error = 0.0
    for row in rows:
        data = (root / row["path"]).read_bytes()
        try:
            decision, raw, elapsed = analyze(model, data)
        except ValueError as exc:
            statuses["invalid_input"] += 1
            cases.setdefault(row["label"], {"input": row["path"], "status": "invalid_input", "error": str(exc)})
            continue
        if baseline is not None:
            image, _ = sanitize(decode(data))
            prior = baseline.logits(preprocess(image, baseline.meta))
            np.testing.assert_allclose(raw, prior, rtol=2e-3, atol=2e-3)
            parity_error = max(parity_error, float(np.abs(raw - prior).max()))
        name = row["label"]
        label = (decision["prediction"] or {}).get("label")
        targets.append(names.index(name))
        logits.append(raw)
        times.append(elapsed)
        decisions.append(label)
        statuses[decision["status"]] += 1
        per_class[name]["tested"] += 1
        per_class[name]["accepted"] += label is not None
        per_class[name]["accepted_correct"] += label == name
        cases.setdefault(name, {"input": row["path"], "status": decision["status"], "prediction": label,
                                "warnings": decision["warnings"], "raw_top_label": names[int(raw.argmax())]})
    targets, logits = np.asarray(targets), np.vstack(logits)
    predicted = logits.argmax(axis=1)
    report = classification_report(targets, predicted, labels=list(range(len(names))), target_names=names,
                                   output_dict=True, zero_division=0)
    recalls = [report[name]["recall"] for name in names if report[name]["support"]]
    accepted = sum(label is not None for label in decisions)
    correct = sum(label == names[target] for label, target in zip(decisions, targets))
    temperature = model.meta.get("reliability", {}).get("temperature", 1.0)
    return {"size": len(rows), "scored": len(targets), "overall_accuracy": float((predicted == targets).mean()),
            "balanced_accuracy_observed_classes": float(np.mean(recalls)), "macro_f1": report["macro avg"]["f1-score"],
            "classification": report, "confusion_matrix": confusion_matrix(targets, predicted, labels=range(len(names))).tolist(),
            "calibration_raw": calibration(confidence_scores(logits), targets),
            "calibration_scaled": calibration(confidence_scores(logits, temperature), targets),
            "accepted": accepted, "accepted_correct": correct, "accepted_accuracy": correct / accepted if accepted else None,
            "outcomes": dict(statuses), "per_class": {name: dict(counts) for name, counts in per_class.items()},
            "first_by_class": cases, "latency_preprocessing_and_onnx": measure_latency(times),
            "max_absolute_logit_delta_from_previous_release": parity_error if baseline else None}

def encoded(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

def synthetic_negatives(leaf):
    original = decode(leaf)
    framed = Image.new("RGB", (480, 480), "#ececec")
    ImageDraw.Draw(framed).rectangle((0, 0, 479, 39), fill="#303743")
    ImageDraw.Draw(framed).text((20, 14), "Photo viewer     Home     Settings", fill="white")
    ImageDraw.Draw(framed).text((60, 56), "Downloads / Leaf image", fill="black")
    framed.paste(original.resize((320, 320)), (80, 95))
    return {"blur": encoded(original.filter(ImageFilter.GaussianBlur(14))),
            "screenshot": encoded(framed), "corrupt": b"\xff\xd8\xff\xe0\x00"}

def negatives(model, crop_root, nonleaf_root, car, leaf):
    cases = []
    def record(name, category, data):
        try:
            decision, _, _ = analyze(model, data)
            cases.append({"input": name, "category": category, "status": decision["status"],
                          "warnings": decision["warnings"], "accepted": decision["prediction"] is not None})
        except ValueError as exc:
            cases.append({"input": name, "category": category, "status": "invalid_input",
                          "error": str(exc), "accepted": False})

    for folder in UNSUPPORTED_CROPS:
        files = sorted(path for path in (crop_root / folder).glob("*") if path.is_file())
        if len(files) < 40:
            raise ValueError(f"Expected at least 40 labeled negative crop images in {folder}.")
        for index in np.linspace(0, len(files)-1, 40, dtype=int):
            record(files[index].name, folder, files[index].read_bytes())
    for path in sorted(nonleaf_root.iterdir()):
        if path.is_file():
            record(path.name, "non_leaf_photo", path.read_bytes())
    record(car.name, "non_leaf_photo", car.read_bytes())
    for category, data in synthetic_negatives(leaf.read_bytes()).items():
        record(category, category, data)
    totals = {}
    for case in cases:
        counts = totals.setdefault(case["category"], Counter())
        counts["total"] += 1
        counts["rejected"] += not case["accepted"]
    return {"categories": {name: dict(count) for name, count in totals.items()}, "cases": cases}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("ml/datasets/splits.json"))
    parser.add_argument("--plantvillage", type=Path, default=Path("ml/datasets/plantvillage/raw/color"))
    parser.add_argument("--plantdoc", type=Path, default=Path("ml/datasets/plantdoc-compatible"))
    parser.add_argument("--nonleaf", type=Path, default=Path("ml/datasets/negative-smoke"))
    parser.add_argument("--car", type=Path, default=Path("ml/datasets/reliability-negatives/car.jpg"))
    parser.add_argument("--attach", action="store_true", help="Attach measured summaries to the model release metadata.")
    args = parser.parse_args()
    model = Runtime(args.model)
    baseline = Runtime(args.baseline) if args.baseline else None
    if baseline and baseline.meta["labels"] != model.meta["labels"]:
        parser.error("Baseline class order differs.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    test = [row for row in manifest["rows"] if row["split"] == "test"]
    field, excluded = field_rows(args.plantdoc, args.manifest, model.meta["labels"], plantdoc=True)
    report = {
        "version": model.meta["version"], "baseline": baseline.meta["version"] if baseline else None,
        "labels": model.meta["labels"], "plantvillage_source": manifest["dataset"],
        "plantdoc_source": "https://github.com/pratikkayal/PlantDoc-Dataset",
        "plantdoc_excluded": excluded, "validation_fit": model.meta["reliability"]["fit"],
        "support_classifier": {key: value for key, value in model.meta["reliability"].get("support_classifier", {}).items()
                               if key != "weights"},
        "thresholds": {key: model.meta["reliability"][key] for key in ("temperature", "entropy_max", "distance_max")}
                      | {key: model.meta[key] for key in ("threshold", "margin")},
        "plantvillage": summarize(model, args.plantvillage, test, baseline),
        "plantdoc": summarize(model, args.plantdoc, field, baseline),
        "unsupported": negatives(model, args.plantvillage, args.nonleaf, args.car, args.plantvillage / test[0]["path"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.attach:
        controlled = report["plantvillage"]
        field = report["plantdoc"]
        meta = model.meta | {
            "evaluation": {"accuracy": controlled["overall_accuracy"], "examples": controlled["size"],
                           "macro_f1": controlled["macro_f1"], "accepted": controlled["accepted"]},
            "external_evaluation": {"accuracy": field["overall_accuracy"], "examples": field["size"],
                                    "accepted": field["accepted"], "source": "PlantDoc"},
        }
        metadata = args.model / "metadata.json"
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        temporary.replace(metadata)
    print({key: (report[key]["size"], report[key]["accepted"], report[key]["accepted_accuracy"])
           for key in ("plantvillage", "plantdoc")})
    print(report["unsupported"]["categories"])

if __name__ == "__main__":
    main()

