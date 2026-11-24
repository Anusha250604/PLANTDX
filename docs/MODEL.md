# Model Architecture & Transfer Learning Strategy

## 1. Primary Model: EfficientNetB0 Transfer Learning

### Architecture Rationale
EfficientNet uses compound scaling to uniformly scale depth, width, and resolution using a fixed compound coefficient ($\phi$). For botanical leaf image analysis, EfficientNetB0 provides state-of-the-art representation capacity with only ~5.3 million parameters, making it fast for CPU/edge inference while maintaining high accuracy.

### Layer Topology
```
Input Image (224x224x3)
         ↓
Realistic Botanical Data Augmentation (RandomFlip, Rotation, Zoom, Translation)
         ↓
EfficientNetB0 Backbone (Pre-trained on ImageNet-1k)
         ↓
Global Average Pooling 2D
         ↓
Dropout (Rate: 0.3)
         ↓
Dense (Units: num_classes, Activation: Softmax)
```

---

## 2. Two-Stage Training Protocol

### Stage 1: Feature Extraction
* **Backbone Status**: All convolutional and MBConv layers frozen (`trainable = False`).
* **Objective**: Train the newly initialized dense classification head without corrupting pre-trained feature detectors in early layers.
* **Optimizer**: Adam with learning rate $\eta = 10^{-3}$.
* **Loss**: Categorical Crossentropy.
* **Epochs**: 10–15 epochs.

### Stage 2: Fine-Tuning
* **Backbone Status**: Top 20 layers unfrozen (`trainable = True`).
* **Batch Normalization**: Batch Normalization layers remain frozen to preserve running mean and variance statistics learned on ImageNet.
* **Optimizer**: Adam with reduced learning rate $\eta = 10^{-5}$ to prevent catastrophic forgetting.
* **Epochs**: 10–15 epochs.

### Training Callbacks
* **`ModelCheckpoint`**: Saves best model weights based on `val_accuracy`.
* **`EarlyStopping`**: Halts training if `val_loss` does not improve for 4–5 consecutive epochs with `restore_best_weights=True`.
* **`ReduceLROnPlateau`**: Reduces learning rate by factor of 0.2 if validation loss plateaus for 2–3 epochs.
* **`CSVLogger`**: Persists training and validation metrics per epoch to generate training curves.

---

## 3. Baseline Comparison Model: Simple CNN

To quantify the performance advantage of transfer learning in the college project defense, a baseline Convolutional Neural Network is implemented in `ml/src/model.py`:

```
Input (224x224x3) -> Rescaling(1/255)
  ↓
Conv2D (32 filters, 3x3, ReLU) -> BatchNorm -> MaxPool2D (2x2)
  ↓
Conv2D (64 filters, 3x3, ReLU) -> BatchNorm -> MaxPool2D (2x2)
  ↓
Conv2D (128 filters, 3x3, ReLU) -> BatchNorm -> MaxPool2D (2x2)
  ↓
Flatten -> Dense (128 units, ReLU) -> Dropout (0.3) -> Dense (num_classes, Softmax)
```

### Empirical Comparison Matrix
| Metric | Baseline Simple CNN | EfficientNetB0 (Ours) |
|---|---|---|
| Backbone Initialization | Random | ImageNet-1k |
| Feature Hierarchy | 3 Conv Blocks | Compound Scaled MBConv |
| Parameter Count | ~3.8M | ~5.3M (Transfer-tuned) |
| Generalization on Field Crops | Prone to overfitting | Robust representations |
| Grad-CAM Layer | `conv3` | `top_conv` |
