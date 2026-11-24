# PlantDx — Model Architecture & Deep Learning Specification

**Project:** PlantDx — Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Workspace:** `D:\codes\plant-disease-ai`  
**Phase:** Stage 2, Phase 2.2 — Dataset and Model Documentation  
**Status:** Verified Against Primary Empirical Artifacts  

---

## 1. Deep Learning Architectures Overview

PlantDx implements two distinct deep convolutional neural network architectures to scientifically benchmark transfer learning against an empirical baseline:
1. **Custom Baseline Simple CNN**: A 4-stage convolutional neural network trained from scratch on PlantVillage data to establish a rigorous performance benchmark.
2. **EfficientNet-B0 Transfer Learning**: An optimized transfer-learning classifier combining an ImageNet-pretrained compound-scaled backbone with a custom global average pooling dense head and Grad-CAM visual interpretability.

---

## 2. Baseline Simple CNN Architecture

### 2.1 Architectural Topology
Defined in [`ml/src/model.py:build_baseline_cnn`](../ml/src/model.py):
* **Input Resolution**: `(None, 224, 224, 3)` (RGB normalized to $[0.0, 1.0]$ via `Rescaling(1./255)`).
* **Convolutional Block 1**:
  - `Conv2D(filters=32, kernel_size=(3, 3), padding="same", activation="relu")`
  - Output shape: `(None, 224, 224, 32)` | Parameter count: $(3 \times 3 \times 3 \times 32) + 32 = \mathbf{896}$
  - `MaxPooling2D(pool_size=(2, 2))` &rarr; Output shape: `(None, 112, 112, 32)`
* **Convolutional Block 2**:
  - `Conv2D(filters=64, kernel_size=(3, 3), padding="same", activation="relu")`
  - Output shape: `(None, 112, 112, 64)` | Parameter count: $(3 \times 3 \times 32 \times 64) + 64 = \mathbf{18,496}$
  - `MaxPooling2D(pool_size=(2, 2))` &rarr; Output shape: `(None, 56, 56, 64)`
* **Convolutional Block 3**:
  - `Conv2D(filters=128, kernel_size=(3, 3), padding="same", activation="relu")`
  - Output shape: `(None, 56, 56, 128)` | Parameter count: $(3 \times 3 \times 64 \times 128) + 128 = \mathbf{73,856}$
  - `MaxPooling2D(pool_size=(2, 2))` &rarr; Output shape: `(None, 28, 28, 128)`
* **Dense Classification Head**:
  - `Flatten()` &rarr; Output shape: `(None, 100352)` ($28 \times 28 \times 128$)
  - `Dense(units=128, activation="relu")` &rarr; Parameters: $(100,352 \times 128) + 128 = \mathbf{12,845,184}$
  - `Dropout(rate=0.3)` &rarr; Parameters: $0$
  - `Dense(units=38, activation="softmax")` &rarr; Parameters: $(128 \times 38) + 38 = \mathbf{4,902}$

```text
Input (224×224×3)
       │
       ▼
[Conv2D 32, 3×3] ──► [MaxPool 2×2] ──► Feature Map: 112×112×32
       │
       ▼
[Conv2D 64, 3×3] ──► [MaxPool 2×2] ──► Feature Map: 56×56×64
       │
       ▼
[Conv2D 128, 3×3] ──► [MaxPool 2×2] ──► Feature Map: 28×28×128
       │
       ▼
[Flatten] ───────────────────────────► Feature Vector: 100,352
       │
       ▼
[Dense 128, ReLU] ──► [Dropout 0.3] ──► Hidden Vector: 128
       │
       ▼
[Dense 38, Softmax] ─────────────────► Output Logits: 38 Classes
```

### 2.2 Baseline CNN Parameter Breakdown
Inspected directly from [`artifacts/baseline_cnn.keras`](../artifacts/baseline_cnn.keras):
* **Total Parameters**: **12,943,334** ($49.37\text{ MB}$ uncompressed float32 weights)
* **Trainable Parameters**: **12,943,334** ($100\%$)
* **Non-Trainable Parameters**: **0**
* *Architectural Note on Flatten Overhead*: Over **99.2%** of the Baseline CNN's parameters ($12,845,184$ out of $12,943,334$) reside in the transition from the unpooled $28 \times 28 \times 128$ flattened layer to the first 128-neuron dense layer.

---

## 3. Production Model: EfficientNet-B0 Transfer Learning

### 3.1 Compound Scaling Principles
EfficientNet-B0 addresses the parameter inefficiency of standard CNNs by uniformly scaling network depth ($d$), width ($w$), and input resolution ($r$) with a compound coefficient $\phi$:
$$d = \alpha^\phi, \quad w = \beta^\phi, \quad r = \gamma^\phi \quad \text{s.t.} \quad \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$$

EfficientNet-B0 uses Mobile Inverted Bottleneck Convolutions (MBConv) with Squeeze-and-Excitation (SE) attention blocks, allowing rich multi-scale feature extraction with a dramatically smaller parameter footprint.

### 3.2 Layer Topology & Classification Head
Defined in [`ml/src/model.py:build_efficientnet_b0`](../ml/src/model.py):
1. **Input Layer**: `(None, 224, 224, 3)`
2. **Backbone**: EfficientNet-B0 pretrained on ImageNet-1k (16 MBConv blocks).
3. **Penultimate Conv Feature Maps (`top_conv`)**: Shape `(None, 7, 7, 1280)`.
4. **Global Average Pooling**: `GlobalAveragePooling2D()` collapses spatial dimensions ($7 \times 7 \times 1280 \to 1280$), eliminating the massive flattened dense parameter bottleneck found in the Baseline CNN.
5. **Regularization**: `Dropout(rate=0.3)`.
6. **Output Head**: `Dense(units=38, activation="softmax")` producing probabilities over the 38 agricultural classes.

```text
Input Image (224×224×3 RGB)
          │
          ▼
EfficientNet-B0 Backbone (Pretrained on ImageNet-1k)
  ├─ MBConv1 (16 channels)
  ├─ MBConv6 (24 channels)
  ├─ MBConv6 (40 channels)
  ├─ MBConv6 (80 channels)
  ├─ MBConv6 (112 channels)
  ├─ MBConv6 (192 channels)
  ├─ MBConv6 (320 channels)
  └─ Conv2D 'top_conv' (1280 channels, 7×7 feature map) ──► Target for Grad-CAM
          │
          ▼
GlobalAveragePooling2D (7×7×1280 ──► 1280)
          │
          ▼
Dropout (Rate: 0.3)
          │
          ▼
Dense (Units: 38, Activation: Softmax) ──► 38 Class Probabilities
```

### 3.3 EfficientNet-B0 Parameter Breakdown
Inspected directly from [`artifacts/efficientnet_b0.keras`](../artifacts/efficientnet_b0.keras):
* **Total Parameters**: **4,098,249**
* **Trainable Parameters**: **1,391,446** (Stage 2 fine-tuning active weights)
* **Non-Trainable Parameters**: **2,706,803** (Frozen early/mid backbone layers)

---

## 4. Two-Stage Transfer Learning Protocol

To prevent destructive gradient updates from destabilizing pretrained ImageNet representations, training proceeded in two stages:

### 4.1 Stage 1: Feature Extraction
* **Backbone Status**: All 16 MBConv blocks of EfficientNet-B0 frozen (`trainable = False`).
* **Trainable Subnet**: Newly initialized Dense classification head only ($1280 \times 38 + 38 = 48,678$ parameters).
* **Optimizer**: Adam ($\beta_1 = 0.9, \beta_2 = 0.999$, $\epsilon = 10^{-7}$).
* **Learning Rate**: $\eta = 10^{-3}$ ($0.001$).
* **Loss Function**: `sparse_categorical_crossentropy`.
* **Completed Epochs**: 2 epochs.
* **Checkpoint**: Saved to `artifacts/efficientnet_b0_stage1.keras` ($17.62\text{ MB}$).

### 4.2 Stage 2: Fine-Tuning
* **Backbone Status**: Top 20 layers of the EfficientNet-B0 backbone unfrozen (`trainable = True`).
* **Batch Normalization Stabilization**: All `BatchNormalization` layers remained frozen (`trainable = False`) to prevent corrupting running mean and variance estimates learned on ImageNet.
* **Trainable Subnet**: $1,391,446$ weights across top MBConv blocks and classification head.
* **Optimizer**: Adam with learning rate scaled down by two orders of magnitude: $\eta = 10^{-5}$ ($0.00001$).
* **Completed Epochs**: 1 fine-tuning epoch.
* **Final Model Artifact**: Saved to `artifacts/efficientnet_b0.keras` ($28.36\text{ MB}$).

---

## 5. Head-to-Head Model Comparison

Both models were trained on the identical PlantVillage 70% training split (38,012 images) and evaluated on the identical untouched 15% test split (8,147 images).

### 5.1 Verified Comparative Metrics Summary
Reconciled from [`artifacts/model_comparison_summary.json`](../artifacts/model_comparison_summary.json):

| Metric / Dimension | Baseline Simple CNN | EfficientNet-B0 Transfer Learning | Empirical Delta | Scientific Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Test Accuracy** | 87.07% (0.8707) | **95.69% (0.9569)** | **+8.62% points** | Pretrained features significantly improve foliar discrimination |
| **Macro Precision** | 85.69% (0.8569) | **95.55% (0.9555)** | **+9.86% points** | Lower false-positive rate across under-represented classes |
| **Macro Recall** | 82.05% (0.8205) | **94.10% (0.9410)** | **+12.05% points** | Much higher sensitivity to subtle fungal spot lesions |
| **Macro F1-Score** | 82.61% (0.8261) | **94.60% (0.9460)** | **+11.99% points** | Robust multiclass harmonic balance |
| **Weighted Precision** | 87.93% (0.8793) | **95.94% (0.9594)** | **+8.01% points** | Proportional performance across major crop classes |
| **Weighted Recall** | 87.07% (0.8707) | **95.69% (0.9569)** | **+8.62% points** | Mirrors test accuracy across stratified class weights |
| **Weighted F1-Score** | 86.87% (0.8687) | **95.65% (0.9565)** | **+8.78% points** | High weighted diagnostic confidence |
| **Test Loss** | 0.4088 | **0.1382** | **-66.19% loss** | Sharper probability distribution over ground truth |
| **Total Parameters** | 12,943,334 | **4,098,249** | **-8,845,085** | **68.34% parameter reduction** via GAP architecture |
| **Model Size on Disk** | 155.37 MB | **28.36 MB** | **-127.01 MB** | **81.75% lighter** memory footprint |
| **Training Time** | 5,024.84 s (83.75 min) | 5,946.29 s (99.10 min) | +15.36 min | Transfer learning required 2-stage fine-tuning |
| **Test Split Samples** | 8,147 | 8,147 | Identical | Tested on exact same stratified test partition |

### 5.2 Mathematical Derivation of Parameter Reduction
$$\text{Reduction (\%)} = \left(\frac{12,943,334 - 4,098,249}{12,943,334}\right) \times 100\% = \left(\frac{8,845,085}{12,943,334}\right) \times 100\% = \mathbf{68.34\%}$$

---

## 6. Explainable AI: Grad-CAM Saliency Engine

### 6.1 Algorithmic Formulation
PlantDx integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visually audit predictions. Grad-CAM computes the gradient of the predicted logit $y^c$ (prior to softmax) with respect to the feature map activations $A^k$ of convolutional layer `top_conv`:

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^{U} \sum_{j=1}^{V} \frac{\partial y^c}{\partial A_{i,j}^k}$$

Where:
* $Z = U \times V = 7 \times 7 = 49$ spatial units.
* $\alpha_k^c$ represents the importance weight of channel $k$ for class $c$.

The class-discriminative saliency heatmap $L_{\text{Grad-CAM}}^c$ is computed as:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k=1}^{1280} \alpha_k^c A^k \right)$$

Applying **ReLU** ensures that the visualization highlights only features that positively support the target class $c$.

### 6.2 Heatmap Rendering & Blending Pipeline
1. **Target Layer Extraction**: Feature maps extracted from penultimate layer `top_conv` ($7 \times 7 \times 1280$).
2. **Gradient Backpropagation**: `tf.GradientTape` computes $\frac{\partial y^c}{\partial A}$.
3. **Channel Weighting**: Global average pooling across spatial axes generates 1,280 channel weights.
4. **Linear Combination & ReLU**: Weighted combination is rectified and normalized to $[0.0, 1.0]$.
5. **Bilinear Upsampling**: $7 \times 7$ heatmap is upsampled to the original image dimensions ($224 \times 224$ or $256 \times 256$).
6. **OpenCV JET Colormap Application**: Values mapped from Blue ($0.0$, background/irrelevant) to Red ($1.0$, peak saliency).
7. **Alpha-Blending**: Blended using linear addition:
   $$\text{Overlay} = 0.45 \times \text{Colormap} + 0.55 \times \text{Original Image}$$

---

### 6.3 Empirical Grad-CAM Audit Findings
Verified against [`artifacts/gradcam_results.json`](../artifacts/gradcam_results.json):

```text
Grad-CAM Saliency Highlights:
Corn Common Rust (99.86%):       [████████████████████] Peak activations tightly align on raised pustules
Potato Early Blight (99.86%):    [████████████████████] Concentric necrotic target spots highlighted
Grape Black Rot (99.85%):        [████████████████████] Localized exactly on dark circular necrotic lesions
Apple Cedar Rust (63.98%):       [█████████████░░░░░░░] Yellow-orange gall aecial clusters highlighted
Tomato Target Spot (66.09%):     [█████████████░░░░░░░] Model focused on healthy tissue, missing lesions (DEBUG)
```

> [!NOTE]
> **Non-Causal Interpretability Disclaimer**:  
> Grad-CAM visualizes spatial regions correlated with the model's forward activations. It does **not** provide causal biological proof of pathogen etiology. Grad-CAM can reveal when a model classifies based on staging artifacts rather than plant pathology.

---

## 7. Model Strengths, Limitations & Failure Modes

### 7.1 Architectural Strengths
1. **High Laboratory Precision**: 95.69% accuracy across 38 diverse classes under controlled conditions.
2. **Parameter & Memory Efficiency**: 4.10M parameters (28.36 MB), enabling sub-second CPU inference ($~67\text{ ms}$ for Grad-CAM).
3. **Transparent Saliency**: Immediate visual feedback allowing human agronomists to spot-check predictions.

### 7.2 Known Limitations & Failure Modes
1. **Severe In-The-Wild Domain Shift**: Drops from 95.69% on PlantVillage to **21.49% Top-1** on PlantDoc due to complex field backgrounds.
2. **Coarse Spatial Resolution**: The $7 \times 7$ spatial grid of `top_conv` cannot resolve micro-scale fungal hyphae or pinpoint single punctate bacterial specks.
3. **Single-Leaf Frame Dominance**: Designed for images where a single leaf occupies the foreground; fails on dense canopies or multi-leaf overlapping clusters.

