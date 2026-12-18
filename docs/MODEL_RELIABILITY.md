# Model reliability upgrade

## Audit and cause

The previous release, `pv-tomato-potato-1.1`, is a CPU MobileNetV3-Small with six genuinely trained outputs. Both healthy classes are present. The checkpoint and ONNX checksums, manifest class order and exported class mapping agree. Training and inference both decode to RGB, apply EXIF orientation, re-encode JPEG at quality 93, resize to 224 × 224, and use ImageNet normalization. ONNX receives contiguous float32 NCHW tensors. The network was exported in evaluation mode and returns logits. The previous pipeline applied softmax once. All 1,064 PlantVillage and PlantDoc evaluation inputs had identical logits in both ONNX releases on this machine.

The previous release interpreted overconfident closed-set scores after a color heuristic and score/margin checks. It lacked a check against the visual features of supported inputs, and the UI rounded high scores to 100%. The earlier training manifest contains 1,854 train, 1,008 validation and 1,021 test images. It uses published leaf groups where available, decoded-pixel deduplication, and loss weighting. The health classes were imbalanced, especially healthy potato, with 104 train and 24 test images.

A read-only replay found one saved tomato late blight scan matching the reported symptom. Its stored model score was 99.9924%. Release 1.3 rejected its stored JPEG as framed and outside the support boundary. Its embedding distance was 0.2875 versus a threshold of 0.1573. The image has no independent disease label, so this establishes that unsupported input previously reached a confident prediction. It does not establish the leaf's condition. The prior scan and its original score remain in history.

## Release 1.3

Release 1.3 retains the original disease weights. The new ONNX graph also returns the existing 576-dimensional pooled feature vector. Training features fit 24 cosine reference prototypes and a logistic support classifier. Blueberry, peach, and strawberry supplied 740 labeled negative training images and 356 separate validation negatives. Apple, grape, pepper and soybean were reserved for negative evaluation. The support head classifies image embeddings independently of disease logits and adds no neural network pass.

The disease temperature was fitted on 1,008 validation examples by minimizing negative log likelihood. The resulting temperature is 1.4366. The selected minimum score, minimum top-two margin, and maximum normalized entropy are 0.65, 0.25, and 0.50. The cosine and logistic thresholds were also fitted on validation data. The existing confidence preference can raise the release minimum. Quality checks reject corrupted images, weak leaf color, heavy blur, poor exposure, and some screenshots with prominent frame boundaries.

The history and PDF store the outcome and release version. Unsupported inputs do not get disease names or scores. Uncertain results provide retake guidance. Accepted healthy and possible disease results can generate genuine Grad-CAM. Existing 1.1 scans can still generate explanations from the verified unchanged weights. Corrupt images return HTTP 422 and create no scan.

## Measured results

| Measure | PlantVillage holdout | External PlantDoc |
| --- | ---: | ---: |
| Images | 1,021 | 43 |
| Top-1 disease classifier accuracy | 95.89% | 39.53% |
| Balanced accuracy across observed classes | 95.09% | 37.28% |
| Six-class macro F1 | 0.953 | 0.259 |
| Full pipeline accepted | 937 | 0 |
| Accuracy among accepted | 96.91% | Unavailable |

There were 908 correct accepted PlantVillage predictions and 29 incorrect accepted predictions. PlantDoc includes five of the six labels and no healthy potato photo. On PlantVillage, equal-frequency expected calibration error fell from 2.27% to 1.22%, and negative log likelihood fell from 0.1534 to 0.1265. Temperature scaling preserves the winning label. It does not establish calibration on field images.

The release rejected 108/160 held-out leaves from unseen crops, including apple 37/40, grape 25/40, pepper 23/40 and soybean 23/40. It rejected all five non-leaf photos, including the car and astronaut, plus a transformed blurry image, a composed screenshot with text and borders, and corrupt bytes. A separately pinned soybean photo is an expected failure in the API suite. Mixed backgrounds, unsupported crops and cropped or frameless screenshots remain limitations. Zero accepts on PlantDoc make this release suitable for controlled demonstrations, with insufficient evidence for field diagnosis.

See [full evaluation](results/reliability-1.3.json) for the confusion matrices, class counts, precision, recall, F1, calibration, latency percentiles and input-level rejection outcomes. Inference uses CPU ONNX Runtime. The report's latency covers resize, normalization, ONNX and support scoring after decode and quality checks.

The recorded PlantVillage inference-stage benchmark averaged 19.9 ms, with a 15.9 ms median, 41.3 ms p95 and 62.1 ms p99. The live smoke test measured 99.4 ms for the first upload after model readiness, 23.6 ms median for repeated uploads of the same image, and 5.53 s for the first Grad-CAM request including the lazy PyTorch load.

Backend verification finished with 20 passed and one expected soybean failure. The three frontend tests and production build passed. The live smoke test generated Grad-CAM and both report languages. API tests covered all six labels and Grad-CAM for healthy and disease predictions.

## Reproduce on Windows

Install Python 3.11 and Node.js 22, then run from the project root. See [dataset setup](DATASET.md) and [PlantDoc setup](MODEL_EVALUATION.md) first. Use the archived original manifest and checkpoint. The fitting script verifies the manifest checksum.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -WithTraining
git -C ml/datasets/plantvillage sparse-checkout add raw/color/Apple___healthy raw/color/Grape___healthy raw/color/Pepper,_bell___healthy raw/color/Soybean___healthy raw/color/Blueberry___healthy raw/color/Peach___healthy raw/color/Strawberry___healthy
.venv/Scripts/python.exe -m ml.fit_reliability ml/checkpoints ml/releases/pv-tomato-potato-1.3 ml/datasets/plantvillage/raw/color --version pv-tomato-potato-1.3 --negative-groups ml/datasets/plantvillage/leaf_grouping/leaf-map.json
.venv/Scripts/python.exe -m ml.evaluate_reliability ml/releases/pv-tomato-potato-1.3 docs/results/reliability-1.3.json --baseline ml/checkpoints --attach
.venv/Scripts/python.exe -m ml.verify ml/releases/pv-tomato-potato-1.3
$env:AGRIVISION_RELIABILITY_TEST_MODEL = 'ml/releases/pv-tomato-potato-1.3'
.venv/Scripts/python.exe -m pytest backend/tests -q -rx
```

The negative evaluation reads the original files from `ml/datasets/negative-smoke` and a car image at `ml/datasets/reliability-negatives/car.jpg`. See the sample sources for [astronaut, rocket and coins](https://scikit-image.org/docs/0.20.x/api/skimage.data.html), [the building](https://github.com/scikit-learn/scikit-learn/tree/1.6.1/sklearn/datasets/images), and [the Toyota Corolla](https://commons.wikimedia.org/wiki/File:Toyota_Corolla_Style_(2016_European_version).jpg).

Start each service in its own terminal.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -Service backend -Model ml/releases/pv-tomato-potato-1.3
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -Service frontend
```

The optional disease retraining pipeline now includes controlled scale and translation, broader brightness variation, and neutral background variation. Those augmentations are available for future training and were not used to produce the unchanged disease weights shipped with release 1.3.

## Modified files

- Backend · `backend/app/model.py`, `main.py`, `knowledge.py`, `reports.py`.
- Frontend · `frontend/src/api.ts`, `i18n.ts`, `main.tsx`, `pages.tsx`, `style.css`, `interface.test.tsx`.
- Training and evaluation · `ml/fit_reliability.py`, `evaluate_reliability.py`, `evaluate.py`, `export.py`, `rejection.py`, `train.py`.
- Tests · `backend/tests/test_api.py`, `test_reliability_release.py`.
- Startup and release · `scripts/start.ps1`, `.gitignore`, workspace `.env`, `ml/releases/pv-tomato-potato-1.3`.

