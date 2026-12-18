import argparse
import json
from pathlib import Path

from backend.app.model import MODEL_DIR, Runtime, classify, decode, preprocess, quality, sanitize

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="Directory of independently sourced out-of-scope photos.")
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    model = Runtime(args.model)
    results = []
    for path in sorted(args.directory.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        try:
            image, _ = sanitize(decode(path.read_bytes()))
        except ValueError as exc:
            results.append({"file": path.name, "invalid": str(exc)})
            continue
        logits, distance, support = model.infer(preprocess(image, model.meta))
        result = classify(logits, model.meta, quality(image), distance=distance, support=support)
        results.append({"file": path.name, "status": result["status"], "warnings": result["warnings"],
                        "top_score": result["candidates"][0]["confidence"] if result["candidates"] else None})
    valid = [row for row in results if "status" in row]
    print(json.dumps({"valid_examples": len(valid),
                      "rejected": sum(row["status"] in {"unsupported", "uncertain"} for row in valid),
                      "results": results}, indent=2))

if __name__ == "__main__":
    main()

