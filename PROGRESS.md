# Progress

The workspace now selects the `pv-tomato-potato-1.3` reliability release. See [Model reliability](docs/MODEL_RELIABILITY.md) for measured results, remaining unsupported-crop failures, and the replay of the user's saved scan. The sections below describe the original 1.1 release.

The local app is running with the trained CPU release `pv-tomato-potato-1.1`. Both model checksums passed. A held-out image traveled through the frontend proxy to the live backend, produced a real tomato early blight prediction, reopened from SQLite, generated genuine Grad-CAM, and exported English and Roman Urdu PDFs. The smoke check removed its own scan records.

## Initial decisions

- Start with six PlantVillage classes covering tomato and potato. Source holdings stay in the ignored dataset directory.
- Use SQLite and local images in single-user mode.
- Use ONNX on CPU and load matching PyTorch weights only when an explanation is requested.
- Derive supported classes from release metadata. Store English and Roman Urdu knowledge locally.

## Model and evaluation

MobileNetV3-Small trained for 12 classification-head epochs with an ImageNet backbone, seed 42, and no backbone fine-tuning. PlantVillage color revision `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` supplied the six classes. The training cap was 350 images per class. The resulting manifest contains 1,854 training images, 1,008 validation images, and 1,021 held-out test images. Preparation identified 14 exact duplicates and 1,568 images without a published leaf group among the six source folders.

| Evaluation | Images | Top-1 accuracy | Top-3 accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| PlantVillage held-out | 1,021 | 95.89% | 100.00% | 0.953 |
| PlantDoc compatible test subset | 43 | 39.53% | 79.07% | 0.259 |

PlantVillage weighted F1 was 0.959 and equal-frequency calibration error was 0.023. The final gate used a 0.75 top-score floor and a 0.30 score margin. On PlantVillage it accepted 96.87% and reached 96.66% accuracy among accepted examples. On PlantDoc it accepted 41 of 43 and correctly classified 15 of those. PlantDoc contained five of the six trained classes, with no healthy potato image. The external result shows that accepted model scores can be unreliable under distribution shift. Use this release for educational screening and model demonstration.

The initial gate accepted the building photo in a four-image negative check. After selecting a more conservative gate using validation, the release marked the building, astronaut, rocket, and coins as uncertain. This is a small regression check with a known case that informed the revision.

[PlantVillage metrics](docs/results/evaluation.json) · [PlantDoc metrics](docs/results/plantdoc-evaluation.json) · [Rejection checks](docs/results/rejection.json) · [Learning curves](docs/results/learning-curves.png) · [Confusion matrix](docs/results/confusion-matrix.png) · [Per-class F1](docs/results/per-class-f1.png) · [Class distribution](docs/results/class-distribution.png)

## CPU timings

Measured on this Windows workspace using one held-out PlantVillage leaf. Warm model timings are medians over 20 direct uncached calls. The first HTTP scan followed a readiness check and therefore used an already-loaded ONNX session. The warm HTTP result used repeated uploads of the same image and can benefit from the prediction cache.

| Measurement | Result |
| --- | ---: |
| ONNX session initialization | 83.9 ms |
| ONNX first timed inference / warm median | 4.26 ms / 2.77 ms |
| PyTorch model load / warm median inference | 67.6 ms / 9.51 ms |
| Decode / model preprocessing | 14.6 ms / 1.22 ms |
| First HTTP scan / repeated-image median | 82.0 ms / 15.7 ms |
| Median SQLite write | 2.45 ms |
| Grad-CAM first / subsequent direct call in benchmark process | 97.2 ms / 22.1 ms |
| First HTTP Grad-CAM with PyTorch import on the initial run | 4.27 s |
| Final release HTTP Grad-CAM in the existing process | 168 ms |
| Benchmark process peak working set | 353 MiB |
| ONNX artifact | 6,105,636 bytes |

[Benchmark data](docs/results/benchmark.json) · [Final HTTP smoke check](docs/results/http-smoke-final.json) · [Release metadata](docs/results/metadata.json)

## Tests and remaining work

- Backend Pytest passed all 6 tests, including the trained ONNX and Grad-CAM check. Starlette emitted one transitive AnyIO alias deprecation warning.
- Frontend Vitest passed all 3 tests. The TypeScript and Vite production build succeeded. Edge rendered the dashboard.
- The optional Colab notebook, live camera hardware, independent expert review of Roman Urdu entries, and sustained field operation remain unverified.
- Predictions, candidates, and explanation state are represented in the scan record. A fully normalized database schema and Alembic migrations remain future work. The assistant uses local curated retrieval. Optional LLM providers, Urdu script, INT8 quantization, and comparison architectures are outside the verified release.
- The Windows workspace uses local portable runtimes and application-local Visual C++ DLLs. The system environment was left available for its existing applications.

