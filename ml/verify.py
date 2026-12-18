import argparse
import json
from pathlib import Path

from backend.app.model import MODEL_DIR, Runtime, digest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    model = Runtime(args.directory)
    mapping = json.loads((args.directory / "class_to_index.json").read_text(encoding="utf-8"))
    if mapping != {label: index for index, label in enumerate(model.meta["labels"])}:
        raise SystemExit("Class index mapping does not match the ONNX release metadata.")
    if digest(args.directory / "model.pt") != model.meta["sha256"]["model.pt"]:
        raise SystemExit("PyTorch checkpoint checksum mismatch.")
    print(f'{model.meta["version"]}: ONNX session and both model artifact checksums verified.')
    print("\n".join(model.meta["labels"]))

if __name__ == "__main__":
    main()

