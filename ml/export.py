import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.models import mobilenet_v3_small

class WithEmbedding(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tensor):
        embedding = self.model.avgpool(self.model.features(tensor)).flatten(1)
        return self.model.classifier(embedding), embedding

def export(directory, metadata):
    import onnxruntime as ort
    weights = directory / "model.pt"
    path = directory / "model.onnx"
    model = mobilenet_v3_small(num_classes=len(metadata["labels"]))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    example = torch.zeros((1, 3, 224, 224))
    encoder = WithEmbedding(model).eval() if "reliability" in metadata else model
    names = ["logits", "embedding"] if "reliability" in metadata else ["logits"]
    torch.onnx.export(encoder, example, path, input_names=["image"], output_names=names, opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    generator = torch.Generator().manual_seed(42)
    with torch.inference_mode():
        for tensor in (example, torch.randn(example.shape, generator=generator)):
            actual = session.run(None, {"image": tensor.numpy()})
            expected = encoder(tensor)
            for output, reference in zip(actual, expected if isinstance(expected, tuple) else (expected,), strict=True):
                np.testing.assert_allclose(output, reference.numpy(), atol=2e-3, rtol=2e-3)
    metadata["sha256"] = {item.name: hashlib.sha256(item.read_bytes()).hexdigest() for item in (weights, path)}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (directory / "class_to_index.json").write_text(json.dumps({name: index for index, name in enumerate(metadata["labels"])}, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--root", type=Path, help="Dataset root to recover metadata after an interrupted export.")
    parser.add_argument("--manifest", type=Path, default=Path("ml/datasets/splits.json"))
    parser.add_argument("--version", default="pv-mnv3-1")
    parser.add_argument("--recalibrate", action="store_true", help="Select score thresholds from validation and re-evaluate the held-out split.")
    args = parser.parse_args()
    metadata_path = args.directory / "metadata.json"
    if metadata_path.is_file() and not args.recalibrate:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        if args.root is None:
            parser.error("--root is required when the release metadata has not been exported.")
        from .evaluate import metrics, plots
        from .train import MEAN, STD, collect, data_loader, thresholds

        torch.set_num_threads(4)
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        names = manifest["labels"]
        model = mobilenet_v3_small(num_classes=len(names))
        model.load_state_dict(torch.load(args.directory / "model.pt", map_location="cpu", weights_only=True))
        loader = data_loader(args.root, manifest["rows"], names, "val", 32)
        threshold, margin = thresholds(*collect(model.eval(), loader, torch.device("cpu")))
        evaluation_path = args.directory / "evaluation.json"
        if args.recalibrate:
            loader = data_loader(args.root, manifest["rows"], names, "test", 32)
            evaluation = metrics(*collect(model, loader, torch.device("cpu")), names, threshold, margin)
            evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
        else:
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        summary = {key: val for key, val in evaluation.items() if key not in {"confusion_matrix", "classification"}}
        summary["macro_f1"] = evaluation["classification"]["macro avg"]["f1-score"]
        summary["weighted_f1"] = evaluation["classification"]["weighted avg"]["f1-score"]
        metadata = {"architecture": "mobilenet_v3_small", "version": args.version, "labels": names,
                    "input_size": 224, "mean": MEAN, "std": STD, "dataset": manifest["dataset"], "threshold": threshold,
                    "margin": margin, "evaluation": summary}
        history = json.loads((args.directory / "history.json").read_text(encoding="utf-8"))
        plots(args.directory, history, evaluation, manifest["distribution"])
    export(args.directory, metadata)

if __name__ == "__main__":
    main()

