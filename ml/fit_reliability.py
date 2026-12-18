"""Build a CPU reliability release using training references and validation only."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torchvision.models import mobilenet_v3_small

from backend.app.model import confidence_scores, feature_distance, read_metadata, support_probability
from .export import export
from .prepare import prepare
from .train import collect, data_loader, feature_encoder

NEGATIVE_FIT_CLASSES = ("Blueberry___healthy", "Peach___healthy", "Strawberry___healthy")

def normalized(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)

def fit(logits, targets, distances, support=None):
    def nll(log_temperature):
        prob = confidence_scores(logits, np.exp(log_temperature))
        return -np.log(np.maximum(prob[np.arange(len(targets)), targets], 1e-30)).mean()

    temperature = float(np.exp(minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded").x))
    scores = confidence_scores(logits, temperature)
    ordered = np.sort(scores, axis=1)
    confidence = ordered[:, -1]
    margin = confidence - ordered[:, -2]
    entropy = -(scores * np.log(np.maximum(scores, 1e-30))).sum(axis=1) / np.log(scores.shape[1])
    # Fit a one-class support boundary with fixed nominal 95% validation coverage.
    distance_max = float(np.quantile(distances, 0.95, method="higher"))
    in_range = distances <= distance_max
    if support is not None:
        in_range &= support
    correct = scores.argmax(axis=1) == targets
    choices = []
    for floor in (0.65, 0.75, 0.85, 0.90, 0.95, 0.98):
        for gap in (0.15, 0.25, 0.40, 0.55):
            for uncertainty in (0.20, 0.30, 0.40, 0.50):
                accepted = in_range & (confidence >= floor) & (margin >= gap) & (entropy <= uncertainty)
                count = accepted.sum()
                if count >= 30 and correct[accepted].mean() >= 0.99:
                    choices.append((count, correct[accepted].mean(), floor, gap, uncertainty))
    if not choices:
        raise ValueError("Validation cannot meet the selective accuracy target. Keep the previous release.")
    count, accuracy, floor, gap, uncertainty = max(choices)
    return floor, gap, dict(temperature=temperature, entropy_max=uncertainty, distance_max=distance_max), {
        "examples": len(targets), "accepted": int(count), "accuracy_among_accepted": float(accuracy),
        "raw_nll": float(nll(0)), "calibrated_nll": float(nll(np.log(temperature)))
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("ml/datasets/splits.json"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--negative-groups", type=Path, help="Leaf group mapping for separate unsupported crop training.")
    args = parser.parse_args()
    if args.output.resolve() == args.base.resolve():
        parser.error("Use a separate release directory.")
    torch.set_num_threads(4)
    meta = read_metadata(args.base)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    names = meta["labels"]
    if names != manifest["labels"]:
        parser.error("Manifest and checkpoint label orders differ.")
    training_config = json.loads((args.base / "training-config.json").read_text(encoding="utf-8"))
    if training_config["manifest_sha256"] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
        parser.error("Manifest does not match original training.")
    partitions = {name: [row for row in manifest["rows"] if row["split"] == name] for name in ("train", "val", "test")}
    for group in ("sha256", "group"):
        sets = [{(item["label"], item[group]) if group == "group" else item[group] for item in rows}
                for rows in partitions.values()]
        if any(left & right for i, left in enumerate(sets) for right in sets[i+1:]):
            raise ValueError(f"Overlapping split {group}.")
    base_model = mobilenet_v3_small(num_classes=len(names))
    base_model.load_state_dict(torch.load(args.base / "model.pt", weights_only=True, map_location="cpu"))
    base_model.eval()
    encoder = feature_encoder(base_model)
    train, train_labels = collect(encoder, data_loader(args.root, partitions["train"], names, "train", 32), "cpu")
    validation, labels = collect(encoder, data_loader(args.root, partitions["val"], names, "val", 32), "cpu")
    with torch.inference_mode():
        logits = base_model.classifier(validation).numpy()
    with threadpool_limits(limits=4):
        references = normalized(train.numpy())
        pools = [references[train_labels.numpy() == index] for index in range(len(names))]
        prototypes = normalized(np.concatenate([KMeans(n_clusters=4, n_init=5, random_state=42).fit(pool).cluster_centers_
                                               for pool in pools]))
    support_head = None
    if args.negative_groups:
        negative_manifest = prepare(args.root, args.negative_groups, NEGATIVE_FIT_CLASSES, seed=42, cap=250)
        if {row["sha256"] for row in negative_manifest["rows"]} & set(manifest["all_sha256"]):
            raise ValueError("Unsupported reference images overlap known-crop images.")
        train_loader = data_loader(args.root, negative_manifest["rows"], NEGATIVE_FIT_CLASSES, "train", 32)
        negatives, _ = collect(encoder, train_loader, "cpu")
        training = np.concatenate((references, normalized(negatives.numpy())))
        targets = np.r_[np.ones(len(train)), np.zeros(len(negatives))]
        with threadpool_limits(limits=4):
            gate = LogisticRegression(C=20.0, class_weight="balanced", max_iter=500, random_state=42)
            gate.fit(training, targets)
        weights = gate.coef_[0].astype(np.float32)
        intercept = float(gate.intercept_[0])
        known_validation = support_probability(validation.numpy(), weights, intercept)
        minimum = float(np.quantile(known_validation, 0.02, method="lower"))
        supported = known_validation >= minimum
        loader = data_loader(args.root, negative_manifest["rows"], NEGATIVE_FIT_CLASSES, "val", 32)
        unfamiliar_validation, _ = collect(encoder, loader, "cpu")
        val_negative = support_probability(unfamiliar_validation.numpy(), weights, intercept)
        support_head = {"weights": weights.tolist(), "intercept": intercept, "minimum": minimum,
                        "fit_classes": list(NEGATIVE_FIT_CLASSES), "training_negatives": len(negatives),
                        "validation_negatives": len(val_negative),
                        "validation_negative_rejection": float((val_negative < minimum).mean())}
    else:
        supported = None
    floor, margin, reliability, fit_summary = fit(logits, labels.numpy(),
                                                 feature_distance(validation.numpy(), prototypes), supported)
    if support_head is not None:
        reliability["support_classifier"] = support_head
    prior = {"version": meta["version"], "onnx_sha256": meta["sha256"]["model.onnx"]}
    meta.pop("evaluation", None)
    meta.pop("external_evaluation", None)
    meta.update(version=args.version, threshold=floor, margin=margin,
                reliability=dict(reliability, prototypes=prototypes.tolist(), fit=fit_summary),
                compatible_explanations=[prior])
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.base / "model.pt", args.output / "model.pt")
    shutil.copyfile(args.base / "training-config.json", args.output / "training-config.json")
    export(args.output, meta)
    print(json.dumps(fit_summary, indent=2))

if __name__ == "__main__":
    main()

