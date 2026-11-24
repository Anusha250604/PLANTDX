# Phase 7 — Model Evaluation & Comparison Report

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Evaluation Scope**: Comparative empirical assessment of Baseline CNN vs. EfficientNet-B0 on the untouched 8,147-image test partition.  
**Execution Timestamp**: 2026-10-03  
**Status**: Completed — Phase 7 Official Report  

---

## 1. Objective

The objective of Phase 7 is to conduct a rigorous, empirical evaluation and side-by-side comparison between the two neural network architectures developed in Phase 5 and Phase 6:
1. **Baseline CNN**: A custom 3-block convolutional neural network trained from random initialization.
2. **EfficientNet-B0**: A modern inverted residual architecture initialized with ImageNet weights and adapted using a two-stage transfer learning protocol (frozen backbone classification followed by unfreezing of top convolutional blocks).

Both models are evaluated on the exact same test dataset of 8,147 images across 38 crop disease and healthy classes. This report provides factual, objective metric comparisons without subjective rankings.

---

## 2. Dataset Verification

Dataset integrity was verified prior to metric comparison:
- **Class Count**: Exactly 38 classes (`artifacts/class_names.json`).
- **Data Cleanliness**: Accidental `"color"` class remains verified absent.
- **Split Distribution**:
  - **Training Partition**: 38,012 images (70.0%)
  - **Validation Partition**: 8,146 images (15.0%)
  - **Test Partition**: 8,147 images (15.0%)
  - **Total Images**: 54,305 images
- **Partitioning Policy**: Stratified by class with 21 identical image duplicate groups strictly isolated within single splits to prevent data leakage.
- **Image Input Format**: RGB color images resized to 224x224 pixels.

---

## 3. Models Evaluated

| Attribute | Baseline CNN | EfficientNet-B0 |
| :--- | :--- | :--- |
| **Model Type** | Custom Convolutional Network | Transfer Learning (CNN Backbone) |
| **Backbone Architecture** | 3 Conv2D Blocks (32, 64, 128 filters) | EfficientNet-B0 (MBConv blocks with Squeeze-and-Excitation) |
| **Feature Aggregation** | Flattening (128 x 26 x 26) | GlobalAveragePooling2D |
| **Classification Head** | Dense(128, ReLU) + Dropout(0.3) + Dense(38, Softmax) | Dropout(0.3) + Dense(38, Softmax) |
| **Pretrained Weights** | None (Random He Normal initialization) | ImageNet pretrained (`imagenet`) |
| **Total Parameters** | 12,943,334 | 4,098,249 |
| **Trainable Parameters** | 12,943,334 | 4,056,226 (Stage 2) |
| **Input Preprocessing** | Rescaling to [0, 1] (`1./255`) | EfficientNet standard normalization (`[-1, 1]`) |
| **Training Regimen** | Single-stage Adam ($lr=10^{-3}$) with EarlyStopping | Two-stage: Stage 1 frozen ($lr=10^{-3}$) + Stage 2 fine-tuning top 20 layers ($lr=10^{-5}$) |

---

## 4. Evaluation Methodology

- **Test Set**: Unseen test partition consisting of 8,147 images (`data/plantvillage/splits/test`).
- **Batch Size**: 32 samples per evaluation step.
- **Metrics Tracked**:
  - **Categorical Cross-Entropy Loss**
  - **Top-1 Categorical Accuracy**
  - **Macro-Averaged Precision, Recall, and F1-Score** (equal weight per class)
  - **Weighted-Averaged Precision, Recall, and F1-Score** (weighted by class support)
  - **Per-Class Precision, Recall, F1-Score, and Support**
- **Data Source**: Official evaluation logs and classification reports generated during standardized testing runs (`artifacts/baseline_cnn_metrics.json` and `artifacts/efficientnet_b0_metrics.json`).

---

## 5. Overall Comparison Table

The table below presents the official evaluation metrics for both architectures on the untouched test split:

| Metric | Baseline CNN | EfficientNet-B0 | Absolute Difference (EffNet - Baseline) | Relative / Percentage Point Difference |
| :--- | :--- | :--- | :--- | :--- |
| **Architecture** | Simple CNN (3 Conv Blocks) | EfficientNet-B0 (Transfer Learning) | — | — |
| **Total Parameters** | 12,943,334 | 4,098,249 | -8,845,085 | -68.34% parameter reduction |
| **Training Time (Seconds)** | 5,024.84 | 5,946.29 | +921.45 | +18.34% time increase |
| **Training Time (Minutes)** | 83.75 | 99.10 | +15.36 | +15.36 minutes |
| **Test Samples** | 8,147 | 8,147 | 0 | 0.00% |
| **Test Loss** | 0.4088 | 0.1382 | -0.2706 | -66.19% loss reduction |
| **Test Accuracy** | 0.8707 | 0.9569 | +0.0862 | +8.62 percentage points |
| **Macro Precision** | 0.8569 | 0.9555 | +0.0986 | +9.86 percentage points |
| **Macro Recall** | 0.8205 | 0.9410 | +0.1205 | +12.05 percentage points |
| **Macro F1-Score** | 0.8261 | 0.9460 | +0.1199 | +11.99 percentage points |
| **Weighted Precision** | 0.8793 | 0.9594 | +0.0801 | +8.01 percentage points |
| **Weighted Recall** | 0.8707 | 0.9569 | +0.0862 | +8.62 percentage points |
| **Weighted F1-Score** | 0.8687 | 0.9565 | +0.0878 | +8.78 percentage points |

---

## 6. Accuracy Comparison

- **Baseline CNN Test Accuracy**: 87.07% (7,094 correct predictions out of 8,147 test images).
- **EfficientNet-B0 Test Accuracy**: 95.69% (7,796 correct predictions out of 8,147 test images).
- **Difference**: EfficientNet-B0 achieved **8.62 percentage points higher test accuracy** than the Baseline CNN on the same test set (an increase of 702 correctly classified images).
- **Visualization**: `artifacts/model_accuracy_comparison.png`

---

## 7. Precision Comparison

- **Macro Precision**:
  - Baseline CNN: 85.69%
  - EfficientNet-B0: 95.55%
  - Difference: +9.86 percentage points
- **Weighted Precision**:
  - Baseline CNN: 87.93%
  - EfficientNet-B0: 95.94%
  - Difference: +8.01 percentage points
- **Observation**: EfficientNet-B0 exhibited fewer false positive predictions across classes, notably reducing false positive misclassifications in visually confusable leaf spot categories.

---

## 8. Recall Comparison

- **Macro Recall**:
  - Baseline CNN: 82.05%
  - EfficientNet-B0: 94.10%
  - Difference: +12.05 percentage points
- **Weighted Recall**:
  - Baseline CNN: 87.07%
  - EfficientNet-B0: 95.69%
  - Difference: +8.62 percentage points
- **Observation**: The 12.05 percentage point difference in macro recall demonstrates that the Baseline CNN disproportionately failed to identify positive instances in minority and challenging disease classes, whereas EfficientNet-B0 maintained high sensitivity across classes.

---

## 9. F1-Score Comparison

- **Macro F1-Score**:
  - Baseline CNN: 82.61%
  - EfficientNet-B0: 94.60%
  - Difference: +11.99 percentage points
- **Weighted F1-Score**:
  - Baseline CNN: 86.87%
  - EfficientNet-B0: 95.65%
  - Difference: +8.78 percentage points
- **Observation**: The macro F1 difference (+11.99 percentage points) is notably higher than the weighted F1 difference (+8.78 percentage points), reflecting substantial performance gains in classes with smaller support counts.
- **Visualization**: `artifacts/model_f1_comparison.png`

---

## 10. Parameter Comparison

- **Baseline CNN Total Parameters**: 12,943,334 parameters (51.77 MB uncompressed weights).
  - Primary parameter driver: Dense layer connecting flattened convolutional maps (86,528 dimensions) to 128 hidden units (11,075,712 parameters, 85.6% of network total).
- **EfficientNet-B0 Total Parameters**: 4,098,249 parameters (16.39 MB uncompressed weights).
  - Primary architectural efficiency: Depthwise separable convolutions and Global Average Pooling (GAP) reducing spatial dimensions to a 1,280-dimensional vector prior to the final 38-unit classifier (48,678 classification head parameters).
- **Parameter Difference**: -8,845,085 parameters (**68.34% parameter reduction**).
- **Visualization**: `artifacts/model_parameter_comparison.png`

---

## 11. Training-Time Comparison

- **Baseline CNN Training Time**: 5,024.84 seconds (83.75 minutes) across 3 epochs on CPU.
- **EfficientNet-B0 Training Time**: 5,946.29 seconds (99.10 minutes) across 3 cumulative epochs (2 frozen backbone epochs + 1 fine-tuning epoch) on CPU.
- **Difference**: EfficientNet-B0 required **921.45 additional seconds (15.36 minutes, +18.34%)** of training computation.
- **Factor**: The depth of the 81-layer compound-scaled backbone requires additional forward-backward operations per batch, offset by the significantly lower parameter footprint and faster convergence due to ImageNet feature pretraining.

---

## 12. Per-Class Analysis

The 38 classes were evaluated and compared individually. Full per-class data is preserved in `artifacts/per_class_model_comparison.csv` and summarized in `artifacts/per_class_performance_summary.json`.

### Classes with Largest Positive EfficientNet-B0 F1 Difference

| Class Name | Baseline F1 | EfficientNet-B0 F1 | F1 Difference | Baseline Recall | EfficientNet Recall | Support |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Apple___Cedar_apple_rust` | 0.5484 | 0.9500 | **+0.4016** | 0.4048 | 0.9048 | 42 |
| `Corn_(maize)___Northern_Leaf_Blight` | 0.5822 | 0.9356 | **+0.3534** | 0.4218 | 0.9388 | 147 |
| `Potato___healthy` | 0.6667 | 0.9333 | **+0.2666** | 0.5217 | 0.9130 | 23 |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 0.6154 | 0.8758 | **+0.2604** | 0.9351 | 0.8701 | 77 |
| `Grape___healthy` | 0.7455 | 0.9922 | **+0.2467** | 0.6406 | 1.0000 | 64 |

### Classes with Smallest / Negative EfficientNet-B0 F1 Difference

| Class Name | Baseline F1 | EfficientNet-B0 F1 | F1 Difference | Baseline Precision | EfficientNet Precision | Support |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Squash___Powdery_mildew` | 0.9767 | 0.9982 | **+0.0215** | 0.9647 | 0.9964 | 276 |
| `Orange___Haunglongbing_(Citrus_greening)` | 0.9810 | 0.9970 | **+0.0160** | 0.9938 | 0.9952 | 826 |
| `Corn_(maize)___healthy` | 0.9972 | 1.0000 | **+0.0028** | 0.9943 | 1.0000 | 175 |
| `Corn_(maize)___Common_rust_` | 0.9972 | 0.9944 | **-0.0028** | 0.9944 | 0.9890 | 179 |
| `Tomato___healthy` | 0.9004 | 0.8613 | **-0.0391** | 0.8561 | 0.7613 | 238 |

### Per-Class Overview
- **Positive F1 Differences**: 36 of 38 classes exhibited positive F1 differences favoring EfficientNet-B0.
- **Negative F1 Differences**: 2 classes exhibited slightly lower F1 scores in EfficientNet-B0:
  - `Corn_(maize)___Common_rust_`: -0.0028 (0.9972 vs 0.9944, a difference of 1 test prediction).
  - `Tomato___healthy`: -0.0391 (0.9004 vs 0.8613), where recall improved from 0.9496 to 0.9916, but precision fell from 0.8561 to 0.7613 due to other tomato classes occasionally predicting healthy.
- **Visualization**: `artifacts/per_class_f1_comparison.png`

---

## 13. Key Factual Observations

1. **Accuracy Gain**: EfficientNet-B0 achieved 95.69% test accuracy compared with 87.07% for the Baseline CNN on the same 8,147-image test set (+8.62 percentage points).
2. **Substantial Parameter Reduction**: EfficientNet-B0 utilizes 4,098,249 parameters compared with 12,943,334 parameters in the Baseline CNN, representing a 68.34% reduction in total model weights.
3. **Macro Sensitivity Discrepancy**: The largest metric divergence occurred in macro recall (82.05% vs. 94.10%, a +12.05 percentage point difference), demonstrating that the pretrained feature representations significantly improved identification of lower-support disease classes.
4. **Extreme Category Gains**: In specific classes that the Baseline CNN struggled to recall (such as `Apple___Cedar_apple_rust` recall of 40.48% and `Corn_(maize)___Northern_Leaf_Blight` recall of 42.18%), EfficientNet-B0 achieved recalls of 90.48% and 93.88% respectively.
5. **Computational Cost**: EfficientNet-B0 required 5,946.29 seconds of training time versus 5,024.84 seconds for the Baseline CNN (+15.36 minutes, +18.34%), reflecting the greater layer depth of the compound-scaled inverted residual architecture.

---

## 14. Limitations

1. **Controlled Laboratory Conditions**: The PlantVillage dataset images were collected under uniform lighting with stylized, plain paper backgrounds and centered leaves. Performance on in-situ agricultural field images with complex foliage, varying natural illumination, and shadows has not yet been established.
2. **Absence of External Field Evaluation**: Validation on real-world field datasets (e.g., PlantDoc) has not yet been executed in this phase.
3. **Tomato Healthy Specificity**: In EfficientNet-B0, precision for `Tomato___healthy` dropped to 76.13% (compared to 85.61% in Baseline CNN), indicating increased false positives where diseased tomato leaves are classified as healthy.
4. **Prediction Output Retention**: Prediction-level agreement analysis was not performed because prediction outputs were not previously stored.

---

## 15. Conclusion

The EfficientNet-B0 model achieved 95.69% test accuracy compared with 87.07% for the Baseline CNN on the same 8,147-image test set.

Across the 38 evaluated crop disease and healthy classes, EfficientNet-B0 demonstrated higher macro F1 scores (94.60% vs. 82.61%) and weighted F1 scores (95.65% vs. 86.87%), while operating with 68.34% fewer parameters (4,098,249 vs. 12,943,334).

These empirical findings reflect performance under controlled test conditions using the public PlantVillage dataset. External field-image evaluation has not yet been performed and remains necessary before real-world diagnostic reliability can be characterized.
