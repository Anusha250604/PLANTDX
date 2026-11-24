# Research Limitations & Future Enhancements

## 1. Known Limitations & Research Gaps

### 1.1 Controlled Environment Bias
* **The PlantVillage Constraint**: The primary training set utilizes isolated leaves photographed against homogeneous laboratory backdrops. When exposed to cluttered field scenes with soil, mulch, and overlapping stems, CNNs can suffer from false positives or reduced sensitivity.
* **Lighting Disparities**: Fluorescent or controlled flash lighting in training sets does not capture extreme daylight shadows, high noon specular glare, or dusk color temperatures.

### 1.2 Co-Infection & Single-Label Classification
* Current multiclass classification assigns a single categorical label per leaf. In commercial agriculture, leaves frequently exhibit multiple concurrent stresses (e.g., Early Blight accompanied by Nitrogen deficiency or Spider Mite damage).

### 1.3 Crop Foliage Only
* The system is optimized for foliar symptoms and does not evaluate root galls, stem vascular browning, or internal fruit decay.

### 1.4 Non-Diagnostic Disclaimer
* Deep learning predictions represent statistical approximations based on visual patterns. They do not substitute for lab-verified bacteriological assays, PCR testing, or licensed agronomist inspections.

---

## 2. Future Enhancements Roadmap
1. **Object Detection & Leaf Segmentation**: Integrate YOLOv8 or Mask R-CNN to localize and segment individual leaves from complex whole-plant field photographs.
2. **Disease Severity & Damaged Area Quantification**: Leverage semantic segmentation (U-Net) to calculate percentage of leaf blade area exhibiting necrosis.
3. **Multi-Label Pathology Classification**: Support simultaneous identification of multiple co-occurring stresses.
4. **Mobile & Edge Deployment**: Quantize model weights to TensorFlow Lite (TFLite) or ONNX format for on-device inference without internet connectivity.
5. **Multilingual Interface**: Localize disease symptoms and IPM guides into regional languages for smallholder farming communities.
