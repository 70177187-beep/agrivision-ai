# Model card

- **Architecture** MobileNetV3-Small with an ImageNet-initialized feature extractor and a crop-specific classification head.
- **Intended use** Educational and preliminary single-leaf screening on CPU.
- **Initial scope** Tomato and potato healthy, early blight, and late blight. The release metadata is the source of truth.
- **Training data** PlantVillage color photos and published leaf grouping. See the artifact training configuration for the specific manifest hash.
- **Evaluation** Held-out group split with per-class metrics and score calibration summary. See [PROGRESS.md](../PROGRESS.md).
- **Limitations** Background bias, imperfect source grouping, class imbalance, field domain shift, related symptom patterns, and unsupported crops. A high score can accompany an unfamiliar image. The green-pixel heuristic can also reject genuine yellowing leaves or accept green non-leaf objects.
- **Decision support** Consult an agriculture expert before treatment. A model score expresses classifier preference and Grad-CAM expresses score influence.

