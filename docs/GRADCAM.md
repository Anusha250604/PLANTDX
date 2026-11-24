# Explainable AI: Grad-CAM Implementation & Theoretical Foundation

## 1. Introduction to Grad-CAM
Gradient-weighted Class Activation Mapping (Grad-CAM) uses the gradients of any target concept (such as the logits for "Tomato Early Blight") flowing into the final convolutional layer to produce a coarse localization map highlighting the important regions in the image for predicting the concept.

In agricultural disease diagnosis, standard CNNs risk learning spurious correlations (such as background soil color, flash glare, or image borders). Grad-CAM provides visual verification that the model is genuinely attending to necrotic lesions, chlorotic halos, or fungal pustules.

---

## 2. Mathematical Formulation

Given an input image $I$, let $A^k$ represent the $k$-th feature map of the target convolutional layer (e.g., `top_conv` in EfficientNetB0), and let $y^c$ be the score (before softmax) for target class $c$.

### Step 1: Neuron Importance Weights ($\alpha_k^c$)
Gradients of the score $y^c$ with respect to feature map activations $A^k$ are computed and globally pooled across spatial dimensions (height $u$ and width $v$):

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^u \sum_{j=1}^v \frac{\partial y^c}{\partial A_{i,j}^k}$$

where $Z = u \times v$ represents the spatial area of the feature map.

### Step 2: Weighted Combination & Rectified Linear Activation
The feature maps are weighted by their importance factors $\alpha_k^c$ and aggregated. A Rectified Linear Unit (ReLU) is applied to discard features that decrease the confidence of class $c$:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$

### Step 3: Normalization & Bilinear Interpolation
The resulting 2D heatmap is normalized to $[0, 1]$:

$$H_{\text{norm}} = \frac{L_{\text{Grad-CAM}}^c - \min(L_{\text{Grad-CAM}}^c)}{\max(L_{\text{Grad-CAM}}^c) - \min(L_{\text{Grad-CAM}}^c) + \epsilon}$$

and upscaled via bilinear interpolation to match the spatial resolution $(H, W)$ of the original leaf image.

---

## 3. Dynamic Convolutional Layer Detection
Rather than hardcoding layer names (which differ across Keras versions or nested submodels), our `GradCAMService` dynamically identifies the target feature map:

```python
def find_target_conv_layer(model: tf.keras.Model) -> Optional[str]:
    # Reverse iteration ensures the deepest feature representation is found
    for layer in reversed(model.layers):
        if "conv" in layer.name.lower() and len(layer.output.shape) == 4:
            return layer.name
```

In EfficientNetB0, the target layer automatically resolves to `top_conv` (shape: `[None, 7, 7, 1280]`).

---

## 4. Visual Superimposition & Interpretation
* **Colormap**: OpenCV `COLORMAP_JET` (Blue = zero attribution, Green = intermediate, Red/Orange = peak salience).
* **Blending Weight**: $\alpha = 0.45$:
  $$\text{Overlay} = \alpha \cdot \text{Colormap}(H_{\text{norm}}) + (1 - \alpha) \cdot \text{Original Image}$$
* **Validation Criteria**:
  * **Concentric Target Spots (Early Blight)**: Peak heatmap activation covers the concentric rings and yellow chlorotic border.
  * **Water-soaked Lesions (Late Blight)**: Activation focuses on dark greasy patches and marginal leaf necrosis.
  * **Healthy Foliage**: Diffuse, balanced activation across the leaf blade without localized intense hotspots.
