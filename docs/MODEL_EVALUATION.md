# Model evaluation

PlantVillage test results describe controlled-background images from the selected classes. Use the split manifest and pinned model release for replication.

```powershell
.venv/Scripts/python.exe -m ml.evaluate ml/datasets/plantvillage/raw/color --out ml/checkpoints/recheck.json
.venv/Scripts/python.exe -m ml.evaluate path/to/field-images --field --out field-results.json
.venv/Scripts/python.exe -m ml.rejection path/to/non-leaf-images
.venv/Scripts/python.exe -m ml.benchmark path/to/held-out-leaf.jpg
```

The field evaluation maps folder names to trained labels and has its own report. Before using the field mode, review class equivalence, licenses, and label quality. Use an independent negative set covering faces, buildings, vehicles, unsupported plants, and miscellaneous objects. Include plain and foliage-rich backgrounds. Calculate false acceptance by category and measure accepted accuracy and coverage at the deployed settings.

For a reproducible external test, retrieve the compatible [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) classification images. The upstream set is web-sourced, and labels and image conditions vary. The evaluator excludes exact decoded-pixel matches with PlantVillage and within the downloaded subset. Near-duplicate overlap can remain.

```powershell
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/pratikkayal/PlantDoc-Dataset ml/datasets/plantdoc
.venv/Scripts/python.exe -m ml.fetch_plantdoc ml/datasets/plantdoc ml/datasets/plantdoc-compatible
.venv/Scripts/python.exe -m ml.evaluate ml/datasets/plantdoc-compatible --plantdoc --out ml/checkpoints/plantdoc-evaluation.json
```

The classification report contains precision, recall, macro and weighted F1, confusion matrix, top-three accuracy, and equal-frequency expected calibration error. The offline score gate covers confidence and margin. The live API also considers image quality and optional crop hints. See [PROGRESS.md](../PROGRESS.md) for measured results.

The small rejection regression uses the astronaut, coins, and Falcon 9 samples from [scikit-image](https://scikit-image.org/docs/0.20.x/api/skimage.data.html) and the China building photo from [scikit-learn's sample images](https://github.com/scikit-learn/scikit-learn/tree/1.6.1/sklearn/datasets/images). These samples are kept in the local dataset directory. The building sample informed the decision to use a more conservative score gate, so this regression measures behavior on known cases.

