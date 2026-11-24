# Exploratory Data Analysis (EDA) Report: PlantVillage Dataset

## 1. Dataset Overview
This report provides empirical findings from the complete exploratory analysis of the PlantVillage dataset prior to deep learning model development.

* **Dataset Source Directory**: `D:\codes\plant-disease-ai\data\plantvillage\splits`
* **Analysis Timestamp**: Automated via `ml/src/eda.py`
* **Partition Strategy**: Stratified 70% Train, 15% Validation, 15% Test with duplicate-group isolation.

---

## 2. Dataset Size & Class Counts
* **Total Image Count**: 54,305
* **Number of Pathological Classes**: 38
* **Minimum Class Size**: 152 images
* **Maximum Class Size**: 5507 images
* **Average Class Size**: 1429.08 images

---

## 3. Class Distribution
The dataset contains 38 categories. The empirical distribution is visualized in `ml/reports/class_distribution.png`.

* **Largest Class**: `Orange___Haunglongbing_(Citrus_greening)` (5507 samples)
* **Smallest Class**: `Potato___healthy` (152 samples)
* **Imbalance Ratio (Max / Min)**: 36.23x
* **Gini Inequality Coefficient**: 0.4

### Imbalance Mitigation Recommendations
- Apply class weighting (sklearn.utils.class_weight) during loss calculation.
- Employ targeted data augmentation for under-represented minor classes.
- Consider Focal Loss or stratified mini-batch sampling.

---

## 4. Train / Validation / Test Partitioning
Partitions maintain exact stratified representation:
* **Training Set**: 38,012 images (70.0%)
* **Validation Set**: 8,146 images (15.0%)
* **Test Set**: 8,147 images (15.0%)

Detailed per-class partition breakdown is plotted in `ml/reports/per_class_split_distribution.png`.

---

## 5. Image Dimensions & Resolutions
Based on empirical inspection of 1000 images:
* **Width Range**: 256px to 256px (Average: 256.0px)
* **Height Range**: 256px to 256px (Average: 256.0px)
* **Most Frequent Resolutions**:
  - 256x256: 1000 images

All inputs will be systematically standardized to 224x224 via bilinear resizing in the preprocessing pipeline.

---

## 6. Image File Formats
Supported image formats detected:
- **.jpg**: 1000 images

---

## 7. Image Quality & Integrity
* **Corrupted Image Count**: 0
* **Small Images (<64px)**: 0
* **Extreme Aspect Ratio Images**: 0
* **Non-RGB Color Space Images**: 0

Corrupt images are isolated by validation and excluded from model feeding without destructive deletion.

---

## 8. Duplicate Image Analysis & Leakage Risk
* **Total Duplicate Groups**: 0
* **Affected Duplicate Instances**: 0
* **Leakage Prevention**: Our Phase 2 partition algorithm clusters duplicate groups into identical splits, preventing identical leaves from appearing across train and test partitions.

---

## 9. Healthy vs. Diseased Distribution
* **Reliability Status**: Reliable based on class naming
* **Healthy Categories**: 12 classes (15,084 images, 27.78%)
* **Diseased Categories**: 26 classes (39,221 images, 72.22%)

---

## 10. Pixel Value Statistics (Sample Size: 1000)
* **Per-Channel RGB Mean [0-255]**: R=118.87, G=124.41, B=104.11
* **Per-Channel RGB Std [0-255]**: R=50.79, G=44.44, B=55.32
* **Per-Channel RGB Mean [0-1]**: R=0.4662, G=0.4879, B=0.4083
* **Observed Pixel Min**: 0.0
* **Observed Pixel Max**: 255.0

---

## 11. Key Findings Relevant to Deep Learning Model Training
1. **Resolution Standardization**: Uniform resizing to $224 \times 224$ matches EfficientNet-B0 native receptive fields.
2. **Channel Normalization**: Green channel shows highest average intensity, reflecting chlorophyll content in leaves.
3. **Class Balancing Strategy**: Due to class size disparities, class weighting or moderate augmentation should be active during training.
4. **Data Leakage Mitigation**: Group-aware splitting prevents optimistic metric inflation.

---

## 12. Dataset Limitations
1. Laboratory background bias (neutral, uniform gray/white surfaces).
2. Absence of complex field clutter (soil, mulch, weeds, companion plants).
3. Homogeneous indoor diffuse lighting lacking direct outdoor solar glare.
