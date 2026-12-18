import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def metrics(logits, labels, names, threshold=0, margin=0):
    probabilities = (logits - logits.max(dim=1, keepdim=True).values).softmax(dim=1).numpy()
    labels = labels.numpy()
    order = np.argsort(-probabilities, axis=1, kind="stable")
    predicted = order[:, 0]
    confidence = probabilities.max(axis=1)
    lead = confidence - np.take_along_axis(probabilities, order[:, 1:2], axis=1)[:, 0]
    correct = predicted == labels
    ece = 0.0
    for indexes in np.array_split(np.argsort(confidence), min(10, len(labels))):
        ece += len(indexes)/len(labels) * abs(correct[indexes].mean() - confidence[indexes].mean())
    accepted = (confidence >= threshold) & (lead >= margin)
    report = classification_report(labels, predicted, labels=list(range(len(names))), target_names=names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(labels, predicted),
        "top3_accuracy": float((order[:, :3] == labels[:, None]).any(axis=1).mean()),
        "ece_equal_frequency": ece, "examples": len(labels), "score_gate_coverage": float(accepted.mean()),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
        "macro_f1": report["macro avg"]["f1-score"], "weighted_f1": report["weighted avg"]["f1-score"],
        "classification": report,
        "confusion_matrix": confusion_matrix(labels, predicted, labels=list(range(len(names)))).tolist(),
    }

def plots(directory: Path, history, evaluation, distribution):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for part in ("train", "val"):
        axes[0].plot([row[part]["loss"] for row in history], label=part)
        axes[1].plot([row[part]["accuracy"] for row in history], label=part)
    for ax, title in zip(axes, ("Loss", "Accuracy")):
        ax.set(title=title, xlabel="Epoch index")
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "learning-curves.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(evaluation["confusion_matrix"], cmap="Greens")
    fig.colorbar(image)
    ax.set(title="Held-out confusion matrix", xlabel="Predicted class index", ylabel="True class index")
    fig.tight_layout()
    fig.savefig(directory / "confusion-matrix.png", dpi=140)
    plt.close(fig)

    scores = [row["f1-score"] for row in list(evaluation["classification"].values())[:len(evaluation["confusion_matrix"])]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(scores)), scores)
    ax.set(title="Held-out per-class F1", xlabel="Class index", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(directory / "per-class-f1.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(distribution["train"]))
    for index, (split, counts) in enumerate(distribution.items()):
        ax.bar(x + index * 0.24, [counts.get(label, 0) for label in distribution["train"]], width=0.24, label=split)
    ax.set(title="Dataset class distribution", xlabel="Class index", ylabel="Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "class-distribution.png", dpi=140)
    plt.close(fig)

def field_rows(root, manifest, names, plantdoc=False):
    excluded = []
    aliases = {
        "Potato___Early_blight": "Potato leaf early blight",
        "Potato___Late_blight": "Potato leaf late blight",
        "Potato___healthy": "Potato leaf",
        "Tomato___Early_blight": "Tomato Early blight leaf",
        "Tomato___Late_blight": "Tomato leaf late blight",
        "Tomato___healthy": "Tomato leaf",
    }
    rows = []
    reference = json.loads(manifest.read_text(encoding="utf-8"))
    seen = set(reference.get("all_sha256", [row["sha256"] for row in reference["rows"]]))
    folders = {path.name.casefold(): path for path in root.iterdir() if path.is_dir()}
    for name in names:
        folder = folders.get((aliases.get(name, "") if plantdoc else name).casefold())
        if folder is None:
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".webp", ".png"}:
                continue
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    dimensions = image.width.to_bytes(4, "little") + image.height.to_bytes(4, "little")
                    checksum = hashlib.sha256(dimensions + image.tobytes()).hexdigest()
            except (OSError, Image.DecompressionBombError, ValueError):
                excluded.append({"image": path.name, "reason": "invalid"})
                continue
            if checksum in seen:
                excluded.append({"image": path.name, "reason": "duplicate"})
                continue
            seen.add(checksum)
            rows.append({"path": path.relative_to(root).as_posix(), "label": name, "split": "field"})
    return rows, excluded

def main():
    import torch
    from torchvision.models import mobilenet_v3_small
    from .train import data_loader, collect

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("ml/datasets/splits.json"))
    parser.add_argument("--model", type=Path, default=Path("ml/checkpoints"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--field", action="store_true", help="Treat root as an independent class-folder dataset.")
    parser.add_argument("--plantdoc", action="store_true", help="Map compatible PlantDoc classification folders.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.model / "metadata.json").read_text(encoding="utf-8"))
    names = metadata["labels"]
    field = args.field or args.plantdoc
    excluded = []
    if field:
        rows, excluded = field_rows(args.root, args.manifest, names, args.plantdoc)
    else:
        rows = json.loads(args.manifest.read_text(encoding="utf-8"))["rows"]
    model = mobilenet_v3_small(num_classes=len(names))
    model.load_state_dict(torch.load(args.model / "model.pt", map_location="cpu", weights_only=True))
    loader = data_loader(args.root, rows, names, "field" if field else args.split, 32)
    logits, targets = collect(model.eval(), loader, torch.device("cpu"))
    result = dict(metrics(logits, targets, names, metadata["threshold"], metadata["margin"]),
                  evaluation_set="PlantDoc test subset" if args.plantdoc else "external field images" if field else args.split,
                  excluded=excluded)
    output = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()

