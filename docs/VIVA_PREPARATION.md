# Viva preparation

| Question | Answer |
| --- | --- |
| What is a CNN? | Convolutional filters learn patterns over local neighborhoods. Hierarchical features combine these patterns to represent larger structures. |
| What does transfer learning reuse? | ImageNet-trained features provide a starting point. A new head learns the project labels and selected layers can later be fine-tuned. |
| Why MobileNetV3? | Depthwise separable convolutions and efficient blocks reduce compute while preserving useful image features. |
| Why align preprocessing? | Different resize or normalization changes the distribution of inputs seen by the network and can alter scores. |
| Why augment only training? | Augmentation introduces variation during learning. Stable validation and test inputs preserve comparability. |
| What does overfitting look like? | Training loss falls while validation loss rises or validation performance stalls. |
| How can leaf photos leak? | Multiple views of one leaf can appear on each side of an image-level split and inflate results. Grouping keeps known views together. |
| What does the confusion matrix show? | Each row counts ground-truth examples and each column counts predicted labels. Diagonal cells are correct predictions. |
| What are precision and recall? | Precision is the share of a class's predictions that are correct. Recall is the share of true examples of a class that are found. |
| How does F1 work? | It is the harmonic mean of precision and recall. Macro F1 gives each class equal weight. |
| What does softmax output? | Relative scores summing to one for the modeled classes. Strong scores can still accompany out-of-scope inputs. |
| What is calibration? | It compares score levels with observed correctness on a specified evaluation distribution. |
| How does Grad-CAM work? | Class-score gradients weight feature maps to show regions influencing that score. |
| Why export ONNX? | An optimized CPU engine can execute the graph independently of the training framework. |
| Why can field performance drop? | Lighting, backgrounds, devices, crop varieties, symptom severity and labeling can differ from controlled imagery. |

