# Dataset

Start with the RGB images and published leaf mappings from [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset). Cite [Mohanty, Hughes and Salathé (2016)](https://doi.org/10.3389/fpls.2016.01419). The [official dataset card](https://huggingface.co/datasets/mohanty/PlantVillage) labels its distribution CC BY-SA 3.0. Confirm terms for the chosen snapshot before redistributing images or derived material.

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset ml/datasets/plantvillage
git -C ml/datasets/plantvillage sparse-checkout set leaf_grouping raw/color/Tomato___Early_blight raw/color/Tomato___Late_blight raw/color/Tomato___healthy raw/color/Potato___Early_blight raw/color/Potato___Late_blight raw/color/Potato___healthy
$revision = git -C ml/datasets/plantvillage rev-parse HEAD
.venv/Scripts/python.exe -m ml.prepare ml/datasets/plantvillage/raw/color --groups ml/datasets/plantvillage/leaf_grouping/leaf-map.json --dataset "PlantVillage color $revision"
```

The manifest records corrupt files, decoded-pixel hashes, exact duplicates, per-class counts and deterministic split assignments. Known images of the same leaf share a split. Images without a published mapping are grouped individually. Near-duplicates and shared plant-level sources can still escape the grouping. Use `--discover` for a compatible upstream class-folder tree and `--train-cap` to limit training images while preserving validation and test splits.

For a source-attributed demonstration image, choose a test row in the manifest and open its original under the dataset directory. Label the demonstration as a PlantVillage sample. For field research, use independently sourced, expert-labeled data with compatible classes and verified licensing.

