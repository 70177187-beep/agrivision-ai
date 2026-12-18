# Model training

Create the manifest using [DATASET.md](DATASET.md). Install the training stack with `scripts/setup.ps1 -WithTraining` and run from the repository root.

```powershell
.venv/Scripts/python.exe -m ml.train ml/datasets/plantvillage/raw/color
.venv/Scripts/python.exe -m ml.verify
```

The default 224 × 224 MobileNetV3-Small uses normalized RGB JPEG derivatives. Training draws two augmented views per image through the frozen ImageNet backbone and caches their features. It fits the classification head with weighted cross-entropy, AdamW, cosine scheduling, and validation-loss checkpoint selection. Add `--fine-tune 3` for low-rate fine-tuning of the final feature blocks. The validation split also selects score and margin cutoffs. Export checks ONNX and PyTorch numeric agreement.

The output includes `model.pt`, `model.onnx`, `metadata.json`, `class_to_index.json`, evaluation, charts, and reproducibility configuration. The [Colab notebook](../ml/notebooks/train_colab.ipynb) runs the same stages and packages the artifacts. Copy these artifacts to the model directory after the run completes.

If training writes a checkpoint but export is interrupted, run `.venv/Scripts/python.exe -m ml.export ml/checkpoints --root ml/datasets/plantvillage/raw/color` to recover the release artifacts. Use `--recalibrate` with `--version <new-version>` to choose a new score gate using validation and regenerate the test summary.

