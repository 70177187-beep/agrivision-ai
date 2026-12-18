# AgriVision AI

The installed reliability release is documented in [Model reliability](docs/MODEL_RELIABILITY.md), including the original overconfidence audit and measured external-image limitations.

**Detect Early. Protect Crops. Grow Smarter.**

Academic project · AI-Powered Crop Disease Detection and Explainable Plant Health Analysis Using Deep Learning and Transfer Learning

Crop photos can help growers and students recognize visible patterns early. AgriVision AI screens a single leaf on the user's computer, shows model scores and uncertainty, and keeps scan history locally. Results are preliminary screening. Consult a local agriculture expert before treatment.

## Windows setup

Use 64-bit Python 3.11, Node.js 22, npm, and PowerShell. The target is an 8 GB Windows laptop with CPU-only inference.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -WithExplainability
```

Start each service in its own terminal from the repository root.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -Service backend
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -Service frontend
```

- Dashboard · http://localhost:5173
- FastAPI OpenAPI interface · http://127.0.0.1:8000/docs
- Model readiness · http://127.0.0.1:8000/api/v1/model/readiness

See [PROGRESS.md](PROGRESS.md) for the actual model, evaluation, and verification status in this workspace.

This workspace also contains portable Python, Node.js, and CPU PyTorch under `.runtime`. The startup scripts can use them directly. Fresh copies of the source should use the setup command and require the Microsoft Visual C++ x64 runtime.

## Install a model

Place the matching `metadata.json`, `model.onnx`, and `model.pt` under `ml/checkpoints`, or set `AGRIVISION_MODEL` in `.env`. Use artifacts from a trusted training run. Run the verification command from the repository root.

```powershell
.venv/Scripts/python.exe -m ml.verify
```

MobileNetV3-Small learns general image features from ImageNet. The training pipeline freezes the feature extractor, trains a new leaf classification head, and can fine-tune the final blocks. ONNX Runtime provides CPU prediction. PyTorch loads on demand for Grad-CAM using matching weights. Supported classes come directly from the verified model metadata.

## Repository

- `frontend/` contains the React, Vite, and TypeScript interface, translation strings, charts, and Vitest suite.
- `backend/` contains the FastAPI REST API, SQLite persistence through SQLAlchemy, image processing, inference, reports, and Pytest suite.
- `ml/` contains dataset preparation, training, evaluation, ONNX export, benchmarking, model verification, and a Colab notebook.
- `knowledge_base/` contains bilingual extension-sourced entries.
- `scripts/` provides Windows setup and startup.
- `storage/` is created on demand for local SQLite data and sanitized images.

## Train or evaluate

Run setup with `-WithTraining`, then follow [dataset preparation](docs/DATASET.md) and [model training](docs/MODEL_TRAINING.md). Colab can run the same Python modules with a GPU. PlantVillage is the initial supervised dataset. Its controlled photos differ from field conditions. See [model evaluation](docs/MODEL_EVALUATION.md) for held-out metrics, deployment gates, and independent evaluation.

## Verify

```powershell
.venv/Scripts/python.exe -m pytest backend/tests -q
Push-Location frontend
npm.cmd test
npm.cmd run build
Pop-Location
```

Set `AGRIVISION_TEST_LEAF` to a real held-out image to enable the trained ONNX and Grad-CAM integration test.

## Troubleshooting

- A model setup message means metadata, ONNX weights, their checksum, or ONNX initialization needs attention. Run `ml.verify` for a direct error.
- Grad-CAM requires the matching PyTorch checkpoint and the CPU PyTorch packages installed by `-WithExplainability`.
- The frontend uses a Vite proxy to port 8000. Start the backend first. Set `AGRIVISION_ORIGIN` if using another trusted frontend origin.
- On Windows, missing runtime DLLs can require the official Microsoft Visual C++ x64 Redistributable.
- Scans are saved automatically. For backups, stop the backend before copying the storage directory.

## Limits and next releases

A single-image classifier cannot reliably recognize every non-plant image, unsupported crop, blur pattern, or mixed-leaf photo. A field dataset, independent unknown-image validation, broader reviewed knowledge coverage, and validated model quantization are natural extensions. The assistant retrieves curated guidance locally. Public deployment requires authentication and authorization, scoped user storage, HTTPS, request rate limits, and a deployment security review.

[Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [User guide](docs/USER_GUIDE.md) · [Model card](docs/MODEL_CARD.md) · [Viva preparation](docs/VIVA_PREPARATION.md)

