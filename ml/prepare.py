import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

def prepare(root, groups, labels, seed=42, cap=0):
    rng = random.Random(seed)
    mapping = json.loads(groups.read_text(encoding="utf-8")) if groups else {}
    seen = {}
    rows = []
    errors = []
    counts = Counter()
    for label in labels:
        folder = root / label
        if not folder.is_dir():
            raise ValueError(f"Missing class directory: {folder}")
        grouped = defaultdict(list)
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    pixels = image.size[0].to_bytes(4, "little") + image.size[1].to_bytes(4, "little") + image.tobytes()
                    checksum = hashlib.sha256(pixels).hexdigest()
            except (OSError, Image.DecompressionBombError, ValueError):
                errors.append(path.relative_to(root).as_posix())
                continue
            if checksum in seen:
                if seen[checksum] != label:
                    raise ValueError(f"Identical image in different classes: {path}")
                counts["duplicates"] += 1
                continue
            seen[checksum] = label
            source = re.sub(r"^[0-9a-f-]{36}___", "", path.stem, flags=re.I).casefold()
            group = next((value for value in mapping.get(source, []) if value.startswith(label + ":::")), None)
            counts["grouped" if group else "unmapped"] += 1
            grouped[group or path.name].append({"path": path.relative_to(root).as_posix(), "label": label, "sha256": checksum, "group": group or path.name})
        ordered = list(grouped.values())
        rng.shuffle(ordered)
        if len(ordered) < 6:
            raise ValueError(f"Need at least six distinct leaves or image groups per class: {label}")
        # Determine all split assignments before applying a cap.
        holdout = max(1, round(len(ordered) * 0.15))
        partitions = {"test": ordered[:holdout], "val": ordered[holdout:2*holdout], "train": ordered[2*holdout:]}
        for split, partition in partitions.items():
            items = [item for group in partition for item in group]
            if cap and split == "train":
                rng.shuffle(items)
                items = items[:cap]
            rows.extend(dict(item, split=split) for item in items)
    return {"seed": seed, "labels": labels, "rows": rows, "all_sha256": sorted(seen), "corrupt": errors, "counts": dict(counts),
            "distribution": {split: dict(Counter(row["label"] for row in rows if row["split"] == split))
                             for split in ("train", "val", "test")}}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--config", type=Path, default=Path("ml/configs/plantvillage.json"))
    parser.add_argument("--out", type=Path, default=Path("ml/datasets/splits.json"))
    parser.add_argument("--dataset", default="PlantVillage color")
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--train-cap", type=int, default=0)
    options = parser.parse_args()
    config = json.loads(options.config.read_text(encoding="utf-8"))
    labels = sorted(path.name for path in options.root.iterdir() if path.is_dir()) if options.discover else config["labels"]
    manifest = prepare(options.root, options.groups, labels, config["seed"], options.train_cap)
    manifest["dataset"] = options.dataset
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("counts", "distribution")}, indent=2))

if __name__ == "__main__":
    main()

