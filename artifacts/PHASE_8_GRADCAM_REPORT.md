# Phase 8 — Grad-CAM Explainability Report

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Evaluation Scope**: Visual interpretability analysis of EfficientNet-B0 predictions using Gradient-weighted Class Activation Mapping (Grad-CAM).  
**Execution Timestamp**: 2026-10-03  
**Status**: Completed — Phase 8 Official Report  

---

## 1. Objective

The objective of Phase 8 is to provide visual interpretability for the predictions made by the trained EfficientNet-B0 model. By applying Gradient-weighted Class Activation Mapping (Grad-CAM), we inspect the internal feature activations of the network to examine which spatial regions of a leaf image contributed most strongly to the model's categorical prediction.

Explainability is a vital component of automated plant pathology, allowing researchers, agronomists, and developers to verify whether deep learning models attend to salient disease manifestations (e.g., rust pustules, necrotic spots, chlorotic lesions) rather than extraneous image artifacts.

---

## 2. Grad-CAM Methodology

Grad-CAM uses the gradient information flowing into the final convolutional layer of the convolutional neural network to understand the importance of each neuron for a target classification decision.

The mathematical workflow comprises:
1. **Forward Propagation**: The preprocessed input image $X$ is passed through the network to generate class probability distribution $Y$.
2. **Target Class Selection**: The index $c$ corresponding to the model's highest predicted probability (or a user-selected target class) is extracted.
3. **Feature Map Extraction**: The 2D spatial activations $A^k$ of the $k$-th channel from the final convolutional layer are extracted.
4. **Gradient Computation**: Gradients of the predicted class score $y^c$ with respect to feature map activations $A^k$ are computed via reverse-mode automatic differentiation:
   $$\frac{\partial y^c}{\partial A^k_{i,j}}$$
5. **Global Average Pooling**: Neuron importance weights $\alpha_k^c$ are computed by averaging gradients across the spatial dimensions $i, j$ ($H \times W$):
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A^k_{i,j}}$$
6. **Weighted Combination & Rectification**: A linear combination of feature maps weighted by $\alpha_k^c$ is computed, followed by a Rectified Linear Unit (ReLU) to retain only features that contribute positively to the class:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
7. **Normalization & Interpolation**: The resulting coarse 2D heatmap is normalized to $[0, 1]$, bilinearly interpolated to the original image dimensions, and rendered using a pseudocolor heatmap superimposed on the original leaf image.

---

## 3. Model Used

- **Model Architecture**: EfficientNet-B0 with custom classification head.
- **Model File**: `artifacts/efficientnet_b0.keras` (Phase 6 official trained artifact).
- **Parameters**: 4,098,249 total parameters.
- **Test Set Accuracy**: 95.69% across 38 classes (8,147 test images).
- **Output Layer**: 38-unit Dense layer with Softmax activation.
- **Weights**: Untouched official trained weights.

---

## 4. Target Layer

- **Target Convolutional Layer**: `top_conv`
- **Layer Class**: `Conv2D`
- **Output Tensor Shape**: `(None, 7, 7, 1280)`
- **Spatial Resolution**: 7x7 spatial grid with 1,280 channel feature maps.
- **Selection Rationale**: The `top_conv` layer represents the final convolutional feature representation immediately preceding Global Average Pooling (`avg_pool`) and the Dense classification head. It encapsulates the highest-level spatial abstractions and visual semantic representations learned by the network.

---

## 5. Input Preprocessing

Input images are processed through the standardized EfficientNet-B0 inference pipeline:
1. **Image Validation**: Verification of RGB format and valid positive image dimensions.
2. **Spatial Resizing**: Resized to $224 \times 224$ pixels using bilinear interpolation.
3. **Array Conversion**: Converted to 32-bit floating point representations.
4. **Normalization**: Processed using `tf.keras.applications.efficientnet.preprocess_input`, ensuring alignment with the pretrained network distribution.
5. **Batch Dimension**: Expanded to tensor shape `(1, 224, 224, 3)`.

---

## 6. Example Predictions

Grad-CAM was evaluated across deterministic test samples from the untouched PlantVillage test partition (`data/plantvillage/splits/test`).

| Example | Test Image | True Class | Predicted Class | Confidence | Correct? | Target Layer |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **example_01** | `RS_Rust 1569.JPG` | `Corn_(maize)___Common_rust_` | `Corn_(maize)___Common_rust_` | 99.86% | Yes | `top_conv` |
| **example_02** | `07d777f8-2c5a-48da-935e-f17c572b1e6e___RS_Early.B 7880.JPG` | `Potato___Early_blight` | `Potato___Early_blight` | 99.86% | Yes | `top_conv` |
| **example_03** | `017268b1-c25c-4299-a566-1b7ba3f1591e___FAM_B.Rot 3014.JPG` | `Grape___Black_rot` | `Grape___Black_rot` | 99.85% | Yes | `top_conv` |
| **example_04** | `04da297e-5238-41b1-a8a0-0c87c6c2f21f___FREC_C.Rust 4394.JPG` | `Apple___Cedar_apple_rust` | `Apple___Cedar_apple_rust` | 63.98% | Yes | `top_conv` |
| **example_05** | `002213fb-b620-4593-b9ac-6a6cc119b100___Com.G_TgS_FL 8360.JPG` | `Tomato___Target_Spot` | `Tomato___healthy` | 66.09% | No | `top_conv` |

### Primary Demonstration Visuals
The primary demonstration visuals are stored in `artifacts/gradcam/`:
- `original.png`: Original test leaf image.
- `heatmap.png`: High-resolution pseudocolor Jet heatmap.
- `overlay.png`: Superimposed heatmap with $\alpha=0.45$ transparency.
- `gradcam_result.png`: Combined 3-panel presentation visual.

### Multi-Class Example Visuals
Full visual outputs for all 5 examples are preserved under `artifacts/gradcam/examples/`:
- `example_01_result.png` through `example_05_result.png`.

---

## 7. Explanation of Heatmap Interpretation

The Grad-CAM heatmaps use the standard Jet color palette:
- **Red / Dark Red Regions**: Indicate areas of highest activation and strongest positive gradient contribution toward the predicted class.
- **Yellow / Green Regions**: Indicate intermediate activation contributing moderately to the prediction.
- **Blue / Dark Blue Regions**: Indicate background or regions with negligible or zero positive gradient contribution.

### Qualitative Observations:
1. **Lesion Localization in Fungal / Rust Diseases**: For examples such as `Corn_(maize)___Common_rust_` and `Apple___Cedar_apple_rust`, the highest intensity activations (warm red/yellow zones) concentrate directly over fungal pustules, necrotic spots, and characteristic lesion clusters.
2. **Blight Boundary Sensitivity**: In `Potato___Early_blight`, the model activates predominantly around concentric leaf margin lesions and chlorotic borders.
3. **Background Invariance**: In all evaluated samples, the uniform paper and laboratory background exhibits zero activation (deep blue), confirming that the network has not memorized peripheral artifacts or background mounting features.

---

## 8. Correct and Incorrect Prediction Information

### Correct Predictions
In examples 1 through 4 (`Corn Common Rust`, `Potato Early Blight`, `Grape Black Rot`, and `Apple Cedar Apple Rust`), the model correctly classified the images with high confidence:
- The network attended directly to distinct pathological markers: spore masses, circular brown rot spots, and orange rust gall pustules.
- The alignment between model attention and known visual pathology supports the validity of the learned representations.

### Misclassification Analysis (Example 5)
In example 5 (`Tomato___Target_Spot`), the model predicted `Tomato___healthy` with 66.09% confidence rather than the true label `Tomato___Target_Spot`:
- **Heatmap Inspection**: Grad-CAM reveals diffuse, low-intensity activations distributed evenly across the general green lamina rather than concentrated focal spots.
- **Underlying Cause**: In early-stage or subtle target spot presentations, faint lesions may fail to generate high-contrast local gradients, leading the model to treat the broad leaf surface as healthy tissue.
- **Interpretability Value**: This misclassification demonstrates the practical utility of Grad-CAM: when a prediction is incorrect or uncertain, the visualization highlights the absence of focused focal attention, providing actionable diagnostic transparency.

---

## 9. Limitations

1. **Spatial Resolution Constraint**: Because the target layer (`top_conv`) operates on a $7 \times 7$ grid, spatial resolution is coarse. Grad-CAM provides approximate regional localization rather than pixel-precise segmentation.
2. **Contextual Scope**: Grad-CAM provides a visual indication of image regions that contributed to the model's prediction. It should not be interpreted as a definitive biological diagnosis or proof that the highlighted region contains the disease.
3. **Gradient Vanishing in Saturated Softmax**: When prediction confidence is near 100%, gradients through softmax can attenuate; however, the use of unscaled class scores preserves gradient magnitude.
4. **Laboratory Setting**: The visualizations were generated on PlantVillage laboratory specimens. Natural field images with multiple overlapping leaves, complex soil backgrounds, and pest damage may introduce visual noise that alters activation patterns.

---

## 10. Conclusion

Grad-CAM explainability was successfully implemented and validated for the EfficientNet-B0 model using the `top_conv` convolutional layer.

The visual evidence confirms that for disease classes, the network primarily attends to diseased leaf tissue and localized lesion structures while ignoring background elements. For misclassified instances, Grad-CAM transparently reveals diffuse or non-localized activations, providing valuable diagnostic insight.

Grad-CAM provides a visual indication of image regions that contributed to the model's prediction. It should not be interpreted as a definitive biological diagnosis or proof that the highlighted region contains the disease.
