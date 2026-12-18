import argparse
import hashlib
import json
import random
from io import BytesIO
from pathlib import Path

import numpy as np
import cv2
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .evaluate import metrics, plots
from .export import export

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def vary_background(image):
    """Gently vary the tone of connected neutral background at the image edges."""
    if torch.rand(()).item() >= 0.35:
        return image
    pixels = np.asarray(image).copy()
    height, width = pixels.shape[:2]
    region = np.zeros((height + 2, width + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (1 << 8)
    for x, y in ((0, 0), (0, height-1), (width-1, 0), (width-1, height-1)):
        corner = pixels[y, x]
        if int(corner.max()) - int(corner.min()) < 20:
            cv2.floodFill(pixels, region, (x, y), (0, 0, 0), (12,)*3, (12,)*3, flags)
    mask = region[1:-1, 1:-1].astype(bool)
    if 0.10 <= mask.mean() <= 0.65:
        offset = int(torch.randint(-20, 21, ()).item())
        pixels[mask] = np.clip(pixels[mask].astype(np.int16) + offset, 0, 255)
    return Image.fromarray(pixels)

class Leaves(Dataset):
    def __init__(self, root, rows, names, training):
        self.root, self.rows = root, rows
        self.index = {label: i for i, label in enumerate(names)}
        augment = [vary_background, transforms.RandomHorizontalFlip(),
                   transforms.RandomAffine(degrees=12, translate=(0.06, 0.06), scale=(0.9, 1.12),
                                           interpolation=transforms.InterpolationMode.BILINEAR, fill=(128, 128, 128)),
                   transforms.ColorJitter(brightness=0.20, contrast=0.15)] if training else []
        self.transform = transforms.Compose([transforms.Resize((224, 224)), *augment,
                                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        item = self.rows[index]
        with Image.open(self.root / item["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            # Match the stored JPEG derivative used for scoring and Grad-CAM.
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=93)
            buffer.seek(0)
            with Image.open(buffer) as derivative:
                tensor = self.transform(derivative.convert("RGB"))
        return tensor, self.index[item["label"]]

def data_loader(root, rows, names, split, batch, training=False, seed=42):
    subset = [row for row in rows if row["split"] == split]
    if not subset:
        raise ValueError(f"No examples for {split}.")
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Leaves(root, subset, names, training), batch_size=batch, shuffle=training, generator=generator)

@torch.inference_mode()
def collect(model, loader, device):
    logits, labels = [], []
    for images, target in loader:
        logits.append(model(images.to(device)).cpu())
        labels.append(target)
    return torch.cat(logits), torch.cat(labels)

def feature_encoder(model):
    return nn.Sequential(model.features, model.avgpool, nn.Flatten(1)).eval()

def epoch(model, loader, device, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, target in loader:
            inputs, target = inputs.to(device), target.to(device)
            logits = model(inputs)
            loss = loss_fn(logits, target)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            n = len(target)
            total_loss += loss.item() * n
            correct += (logits.argmax(1) == target).sum().item()
            count += n
    return {"loss": total_loss/count, "accuracy": correct/count}

def optimize(network, loaders, options, epochs, lr, weights, history, stage):
    optimizer = torch.optim.AdamW([param for param in network.parameters() if param.requires_grad], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best_loss, best_state, stale = float("inf"), None, 0
    for i in range(epochs):
        train = epoch(network, loaders[0], options.device, loss_fn, optimizer)
        val = epoch(network, loaders[1], options.device, loss_fn)
        row = {"stage": stage, "epoch": i+1, "train": train, "val": val}
        history.append(row)
        print(row, flush=True)
        scheduler.step()
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= options.patience:
                break
    network.load_state_dict(best_state)
    return best_loss

def thresholds(logits, targets):
    probabilities = logits.softmax(dim=1)
    scores, indexes = probabilities.topk(2, dim=1)
    correct = indexes[:, 0] == targets
    choices = []
    for floor in (0.65, 0.75, 0.85, 0.9, 0.95):
        for margin in (0.10, 0.2, 0.3):
            accepted = (scores[:, 0] >= floor) & (scores[:, 0] - scores[:, 1] >= margin)
            coverage = float(accepted.float().mean())
            precision = float(correct[accepted].float().mean()) if accepted.any() else 0
            if coverage and precision >= 0.99:
                choices.append((coverage, precision, floor, margin))
    if not choices:
        return 0.95, 0.3
    return max(choices)[2:]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("ml/datasets/splits.json"))
    parser.add_argument("--config", type=Path, default=Path("ml/configs/plantvillage.json"))
    parser.add_argument("--out", type=Path, default=Path("ml/checkpoints"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--fine-tune", type=int)
    parser.add_argument("--version", default="pv-mnv3-1")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed, batch = config["seed"], config["batch_size"]
    args.patience = config["patience"]
    epochs = config["epochs"] if args.epochs is None else args.epochs
    fine = config["fine_tune_epochs"] if args.fine_tune is None else args.fine_tune
    if epochs < 1 or fine < 0:
        parser.error("Use at least one head epoch and a nonnegative fine-tuning epoch count.")
    torch.set_num_threads(config["threads"])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    names, rows = manifest["labels"], manifest["rows"]
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(names))
    model.to(args.device)
    model.features.requires_grad_(False)
    encoder = feature_encoder(model)
    loaders = {name: data_loader(args.root, rows, names, name, batch, name == "train", seed) for name in ("train", "val", "test")}
    print("Extracting frozen MobileNetV3 features", flush=True)
    x_train, y_train = collect(encoder, loaders["train"], args.device)
    x_val, y_val = collect(encoder, loaders["val"], args.device)
    augmented, targets = collect(encoder, loaders["train"], args.device)
    training = TensorDataset(torch.cat((x_train, augmented)), torch.cat((y_train, targets)))
    head_loaders = (DataLoader(training, batch_size=batch, shuffle=True),
                    DataLoader(TensorDataset(x_val, y_val), batch_size=batch))
    counts = y_train.bincount(minlength=len(names)).float()
    weights = (counts.mean() / counts).sqrt().to(args.device)
    history = []
    head_loss = optimize(model.classifier, head_loaders, args, epochs, config["lr"], weights, history, "head")
    if fine:
        head_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model.features[-2:].requires_grad_(True)
        fine_loss = optimize(model, (loaders["train"], loaders["val"]), args, fine, 0.0002, weights, history, "fine-tune")
        if fine_loss >= head_loss:
            model.load_state_dict(head_state)

    model.eval()
    threshold, margin = thresholds(*collect(model, loaders["val"], args.device))
    test = metrics(*collect(model, loaders["test"], args.device), names, threshold, margin)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), args.out / "model.pt")
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (args.out / "evaluation.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    (args.out / "training-config.json").write_text(json.dumps(dict(config, epochs=epochs, fine_tune_epochs=fine,
                                                          manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest()), indent=2), encoding="utf-8")
    export(args.out, {"architecture": "mobilenet_v3_small", "version": args.version, "labels": names,
        "input_size": 224, "mean": MEAN, "std": STD, "dataset": manifest["dataset"], "threshold": threshold,
        "margin": margin, "evaluation": {key: value for key, value in test.items() if key not in {"confusion_matrix", "classification"}}})
    plots(args.out, history, test, manifest["distribution"])
    print(json.dumps({key: test[key] for key in ("accuracy", "top3_accuracy", "examples")}), flush=True)

if __name__ == "__main__":
    main()

