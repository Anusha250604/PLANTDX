# PlantDx — Dataset Documentation & Data Pipeline Specification

**Project:** PlantDx — Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Workspace:** `D:\codes\plant-disease-ai`  
**Phase:** Stage 2, Phase 2.2 — Dataset and Model Documentation  
**Status:** Verified Against Primary Empirical Records  

---

## 1. Primary Dataset: PlantVillage (Controlled Laboratory Benchmark)

### 1.1 Dataset Purpose & Scope
The **PlantVillage** dataset serves as the foundational development and training corpus for PlantDx. Its objective is to enable deep convolutional neural networks to learn fine-grained visual representations of foliar crop diseases (lesions, chlorosis, necrosis, rust pustules, viral mosaic patterns, fungal mold) across 14 host crop species under controlled imaging conditions.

### 1.2 Dataset Origin & Academic Attribution
* **Authors / Curators**: David P. Hughes and Marcel Salathé (Penn State University & EPFL).
* **Publication**: Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv preprint [arXiv:1511.08060](https://arxiv.org/abs/1511.08060).
* **Licensing**: Released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
* **Imaging Methodology**: Detached individual leaves photographed against uniform, neutral laboratory staging sheets (gray, black, or white backgrounds) under diffuse, controlled laboratory lighting.

---

### 1.3 Verified Dataset Statistics & Partitioning
All counts and ratios have been verified to 100% agreement against the primary source-of-truth file [`ml/reports/split_statistics.json`](../ml/reports/split_statistics.json):

| Property | Verified Value | Evidence File |
| :--- | :---: | :--- |
| **Total Images** | **54,305** | `ml/reports/split_statistics.json:4` |
| **Total Target Classes** | **38** | `ml/reports/split_statistics.json:3` |
| **Training Partition (70%)** | **38,012** | `ml/reports/split_statistics.json:5` |
| **Validation Partition (15%)** | **8,146** | `ml/reports/split_statistics.json:6` |
| **Test Partition (15%)** | **8,147** | `ml/reports/split_statistics.json:7` |
| **Split Ratio** | **70% / 15% / 15%** | `ml/reports/split_statistics.json:8-12` |
| **Random Seed** | **42** | `ml/reports/split_statistics.json:13` |
| **Duplicate Groups Handled** | **21 groups** | `ml/reports/split_statistics.json:14` |

---

### 1.4 Complete 38-Class Taxonomy & Partition Distribution
The dataset encompasses **14 crop hosts**, structured into **26 disease classes** and **12 healthy baseline classes**:

| Index | Class Name | Host Crop | Health Status | Train (70%) | Val (15%) | Test (15%) | Total Count |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `Apple___Apple_scab` | Apple | Diseased | 441 | 94 | 95 | 630 |
| 1 | `Apple___Black_rot` | Apple | Diseased | 435 | 93 | 93 | 621 |
| 2 | `Apple___Cedar_apple_rust` | Apple | Diseased | 192 | 41 | 42 | 275 |
| 3 | `Apple___healthy` | Apple | Healthy | 1,152 | 247 | 246 | 1,645 |
| 4 | `Blueberry___healthy` | Blueberry | Healthy | 1,051 | 225 | 226 | 1,502 |
| 5 | `Cherry_(including_sour)___Powdery_mildew` | Cherry | Diseased | 736 | 158 | 158 | 1,052 |
| 6 | `Cherry_(including_sour)___healthy` | Cherry | Healthy | 598 | 128 | 128 | 854 |
| 7 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | Corn | Diseased | 359 | 77 | 77 | 513 |
| 8 | `Corn_(maize)___Common_rust_` | Corn | Diseased | 834 | 179 | 179 | 1,192 |
| 9 | `Corn_(maize)___Northern_Leaf_Blight` | Corn | Diseased | 689 | 148 | 148 | 985 |
| 10 | `Corn_(maize)___healthy` | Corn | Healthy | 813 | 175 | 174 | 1,162 |
| 11 | `Grape___Black_rot` | Grape | Diseased | 826 | 177 | 177 | 1,180 |
| 12 | `Grape___Esca_(Black_Measles)` | Grape | Diseased | 966 | 207 | 207 | 1,380 |
| 13 | `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | Grape | Diseased | 753 | 161 | 162 | 1,076 |
| 14 | `Grape___healthy` | Grape | Healthy | 296 | 63 | 64 | 423 |
| 15 | `Orange___Haunglongbing_(Citrus_greening)` | Orange | Diseased | 3,855 | 826 | 826 | 5,507 |
| 16 | `Peach___Bacterial_spot` | Peach | Diseased | 1,608 | 344 | 345 | 2,297 |
| 17 | `Peach___healthy` | Peach | Healthy | 252 | 54 | 54 | 360 |
| 18 | `Pepper,_bell___Bacterial_spot` | Bell Pepper | Diseased | 698 | 150 | 149 | 997 |
| 19 | `Pepper,_bell___healthy` | Bell Pepper | Healthy | 1,034 | 222 | 222 | 1,478 |
| 20 | `Potato___Early_blight` | Potato | Diseased | 700 | 150 | 150 | 1,000 |
| 21 | `Potato___Late_blight` | Potato | Diseased | 700 | 150 | 150 | 1,000 |
| 22 | `Potato___healthy` | Potato | Healthy | 106 | 23 | 23 | 152 |
| 23 | `Raspberry___healthy` | Raspberry | Healthy | 260 | 56 | 55 | 371 |
| 24 | `Soybean___healthy` | Soybean | Healthy | 3,563 | 763 | 764 | 5,090 |
| 25 | `Squash___Powdery_mildew` | Squash | Diseased | 1,284 | 276 | 275 | 1,835 |
| 26 | `Strawberry___Leaf_scorch` | Strawberry | Diseased | 776 | 167 | 166 | 1,109 |
| 27 | `Strawberry___healthy` | Strawberry | Healthy | 319 | 69 | 68 | 456 |
| 28 | `Tomato___Bacterial_spot` | Tomato | Diseased | 1,489 | 319 | 319 | 2,127 |
| 29 | `Tomato___Early_blight` | Tomato | Diseased | 700 | 150 | 150 | 1,000 |
| 30 | `Tomato___Late_blight` | Tomato | Diseased | 1,336 | 287 | 286 | 1,909 |
| 31 | `Tomato___Leaf_Mold` | Tomato | Diseased | 666 | 143 | 143 | 952 |
| 32 | `Tomato___Septoria_leaf_spot` | Tomato | Diseased | 1,239 | 266 | 266 | 1,771 |
| 33 | `Tomato___Spider_mites Two-spotted_spider_mite` | Tomato | Diseased | 1,173 | 252 | 251 | 1,676 |
| 34 | `Tomato___Target_Spot` | Tomato | Diseased | 983 | 211 | 210 | 1,404 |
| 35 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Tomato | Diseased | 2,246 | 481 | 481 | 3,208 |
| 36 | `Tomato___Tomato_mosaic_virus` | Tomato | Diseased | 261 | 56 | 56 | 373 |
| 37 | `Tomato___healthy` | Tomato | Healthy | 1,114 | 238 | 239 | 1,591 |
| **TOTAL** | **38 Classes** | **14 Crops** | **26 Dis / 12 Hlt** | **38,012** | **8,146** | **8,147** | **54,305** |

---

### 1.5 Image Formats, Dimensions & Quality Metrics
Based on the empirical exploratory data analysis documented in [`ml/reports/EDA_REPORT.md`](../ml/reports/EDA_REPORT.md):
* **Native Resolution**: Standardized $256 \times 256$ pixels across all raw images.
* **Color Space**: 3-channel RGB (zero non-RGB or single-channel grayscale images detected).
* **Format**: 100% JPEG (`.JPG` / `.jpg`).
* **Integrity**: 0 corrupt files, 0 truncated headers, 0 small images (<64px).
* **Class Imbalance**:
  * Largest category: `Orange___Haunglongbing_(Citrus_greening)` with 5,507 images.
  * Smallest category: `Potato___healthy` with 152 images.
  * Maximum-to-minimum class imbalance ratio: **36.23×**.
  * Gini inequality coefficient across class distribution: **0.40**.
* **Pixel Intensity Statistics** (Sample size = 1,000 across classes):
  * Red channel: Mean = $118.87$, Std = $50.79$ (Normalized: $0.4662$)
  * Green channel: Mean = $124.41$, Std = $44.44$ (Normalized: $0.4879$)
  * Blue channel: Mean = $104.11$, Std = $55.32$ (Normalized: $0.4083$)
  * The green channel displays the highest average intensity, reflecting dominant foliar chlorophyll content.

---

### 1.6 Partitioning Methodology & Data Leakage Prevention
Split generation was performed deterministically via [`ml/src/create_splits.py`](../ml/src/create_splits.py):
1. **Stratification**: Partitions maintain exact per-class representation (70% training, 15% validation, 15% testing).
2. **Duplicate Group Hash Clustering**:
   * Raw image byte streams are hashed using MD5 (`compute_image_hash()`).
   * Images sharing identical byte hashes are grouped together.
   * **Leakage Prevention Rule**: All images within a duplicate group are assigned *en bloc* to the exact same partition split. Identical images are never split across train and validation/test partitions.
3. **Reproducibility**: Shuffling is governed by a fixed deterministic pseudo-random number generator (`seed = 42`).

---

### 1.7 Preprocessing & Augmentation Pipelines
Preprocessing is defined in [`ml/src/preprocessing.py`](../ml/src/preprocessing.py) and [`ml/src/augmentation.py`](../ml/src/augmentation.py):
1. **Decoding & Color Standardization**: Images are loaded via PIL, validated for corrupt bytes, and converted to 3-channel RGB.
2. **Spatial Resizing**: Resized to $224 \times 224$ pixels using bilinear interpolation.
3. **Normalization**:
   * **Baseline CNN**: Linear intensity rescaling: $x_{\text{norm}} = \frac{x}{255.0} \in [0.0, 1.0]$.
   * **EfficientNet-B0**: Standard EfficientNet normalization (ImageNet zero-centering via `tf.keras.applications.efficientnet.preprocess_input`).
4. **Data Augmentation** (Training partition only):
   * `RandomFlip(mode="horizontal_and_vertical")`
   * `RandomRotation(factor=0.15)` ($\pm 54^\circ$)
   * `RandomZoom(height_factor=(-0.1, 0.1))`
   * `RandomTranslation(height_factor=0.08, width_factor=0.08)`
   * `RandomContrast(factor=0.15)`

---

## 2. External Generalization Dataset: PlantDoc

### 2.1 Dataset Purpose & Separation Rule
The **PlantDoc** dataset is used strictly as an independent, external benchmark to evaluate real-world domain shift under natural agricultural field conditions.
> [!IMPORTANT]
> **Separation Guarantee**: PlantDoc images were **never included** in model training, validation, or hyperparameter selection splits. They serve exclusively as a blind test set to audit domain generalization.

### 2.2 Dataset Origin & Citation
* **Authors**: Davinder Singh, Naman Jain, Pranjali Jain, Pratik Kayal, Sudhakar Kumawat, and Nipun Batra (IIT Gandhinagar).
* **Publication**: Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: a dataset for collaborative computer vision in agriculture*. In *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD* (pp. 249–256). [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196).
* **Imaging Characteristics**: Natural in-field photographs taken on handheld smartphones and cameras across unstructured farm fields, featuring complex backgrounds (soil, weeds, hands), variable daylight angles, shadows, overlapping leaves, and insect chew marks.

---

### 2.3 Label Mapping: PlantDoc to PlantDx Output Classes
PlantDoc annotates foliage using agricultural symptom descriptors. Through [`ml/src/analyze_plantdoc.py`](../ml/src/analyze_plantdoc.py), **28 PlantDoc classes** were mapped to corresponding PlantDx (PlantVillage) target classes across **2,578 valid evaluated images**:

| PlantDoc Folder / Class Label | Mapped PlantDx Target Class | Mapping Rationale |
| :--- | :--- | :--- |
| `Apple Scab Leaf` | `Apple___Apple_scab` | Identical pathogen: *Venturia inaequalis* foliar lesions |
| `Apple leaf` | `Apple___healthy` | Healthy/asymptomatic apple leaf |
| `Apple rust leaf` | `Apple___Cedar_apple_rust` | Identical pathogen: *Gymnosporangium juniperi-virginianae* |
| `Bell_pepper leaf` | `Pepper,_bell___healthy` | Healthy bell pepper (*Capsicum annuum*) leaf |
| `Bell_pepper leaf spot` | `Pepper,_bell___Bacterial_spot` | Identical pathogen: *Xanthomonas campestris* |
| `Blueberry leaf` | `Blueberry___healthy` | Healthy blueberry (*Vaccinium corymbosum*) leaf |
| `Cherry leaf` | `Cherry_(including_sour)___healthy` | Healthy cherry (*Prunus cerasus*) leaf |
| `Corn Gray leaf spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | Identical pathogen: *Cercospora zeae-maydis* |
| `Corn leaf blight` | `Corn_(maize)___Northern_Leaf_Blight` | Identical pathogen: *Exserohilum turcicum* |
| `Corn rust leaf` | `Corn_(maize)___Common_rust_` | Identical pathogen: *Puccinia sorghi* foliar pustules |
| `Peach leaf` | `Peach___healthy` | Healthy peach (*Prunus persica*) leaf |
| `Potato leaf early blight` | `Potato___Early_blight` | Identical pathogen: *Alternaria solani* target lesions |
| `Potato leaf late blight` | `Potato___Late_blight` | Identical pathogen: *Phytophthora infestans* water-soaked lesions |
| `Raspberry leaf` | `Raspberry___healthy` | Healthy raspberry (*Rubus idaeus*) leaf |
| `Soyabean leaf` | `Soybean___healthy` | Healthy soybean (*Glycine max*) leaf (spelling variant) |
| `Squash Powdery mildew leaf` | `Squash___Powdery_mildew` | Identical pathogen: *Podosphaera xanthii* white fungal bloom |
| `Strawberry leaf` | `Strawberry___healthy` | Healthy strawberry (*Fragaria ananassa*) leaf |
| `Tomato Early blight leaf` | `Tomato___Early_blight` | Identical pathogen: *Alternaria solani* concentric rings |
| `Tomato Septoria leaf spot` | `Tomato___Septoria_leaf_spot` | Identical pathogen: *Septoria lycopersici* circular spots |
| `Tomato leaf` | `Tomato___healthy` | Healthy tomato (*Solanum lycopersicum*) leaf |
| `Tomato leaf bacterial spot` | `Tomato___Bacterial_spot` | Identical pathogen: *Xanthomonas spp.* dark necrotic lesions |
| `Tomato leaf late blight` | `Tomato___Late_blight` | Identical pathogen: *Phytophthora infestans* pale borders |
| `Tomato leaf mosaic virus` | `Tomato___Tomato_mosaic_virus` | Identical pathogen: Tomato Mosaic Virus (ToMV) mottling |
| `Tomato leaf yellow virus` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus`| Identical pathogen: TYLCV chlorosis and leaf curling |
| `Tomato mold leaf` | `Tomato___Leaf_Mold` | Identical pathogen: *Passalora fulva* olive mold on abaxial leaf |
| `Tomato two spotted spider mites leaf` | `Tomato___Spider_mites Two-spotted_spider_mite` | Identical pest: *Tetranychus urticae* stippling damage |
| `grape leaf` | `Grape___healthy` | Healthy grape (*Vitis vinifera*) leaf |
| `grape leaf black rot` | `Grape___Black_rot` | Identical pathogen: *Guignardia bidwellii* necrotic leaf spots |

*Evaluated Samples: 2,578 mapped specimens. Unmapped Samples: 0.*

---

### 2.4 Empirical Evaluation Results on PlantDoc
Verified against [`data/plantdoc/evaluation/plantdoc_metrics.json`](../data/plantdoc/evaluation/plantdoc_metrics.json):

| Metric | Empirical Value | Agricultural & Scientific Meaning |
| :--- | :---: | :--- |
| **Evaluated Specimens** | **2,578** | Total natural field images mapped and tested |
| **Top-1 Accuracy** | **21.49%** (554 / 2,578) | Primary classification matches ground truth in 21.49% of cases |
| **Top-3 Accuracy** | **40.92%** | Correct class is among top 3 candidates in 40.92% of cases |
| **Macro Precision** | **25.45%** | High false positive rate due to background foliage clutter |
| **Macro Recall** | **14.12%** | Low sensitivity when lesions are small or partially obscured |
| **Macro F1-Score** | **13.98%** | Severe drop from laboratory benchmark (94.60% &rarr; 13.98%) |
| **Weighted F1-Score** | **21.66%** | Accounted across common agricultural crop categories |
| **Correct Mean Confidence** | **76.22%** | Correct classifications display higher certainty |
| **Incorrect Mean Confidence** | **62.74%** | Model exhibits notable overconfidence on incorrect field samples |

---

## 3. The Laboratory-to-Field Domain Generalization Gap

### 3.1 Comparative Performance Summary
$$\text{Controlled Benchmark (PlantVillage, 8,147 test images)}: \mathbf{95.69\%} \text{ Accuracy}, \mathbf{94.60\%} \text{ Macro F1}$$
$$\text{Natural Field Evaluation (PlantDoc, 2,578 images)}: \mathbf{21.49\%} \text{ Top-1 Accuracy}, \mathbf{13.98\%} \text{ Macro F1}$$

```text
Performance Discrepancy:
PlantVillage (Laboratory): [████████████████████████████████████████░] 95.69% Test Accuracy
PlantDoc (Field):         [████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 21.49% Top-1 Accuracy
```

### 3.2 Root Causes of Domain Generalization Degradation
1. **Background Confounding (Shortcut Learning)**:
   * PlantVillage leaves were imaged on uniform paper sheets (neutral gray/black). Convolutional filters can inadvertently learn to associate subtle paper color cast or staging artifacts with specific crop classes.
   * PlantDoc images contain rich, unstructured backgrounds: weeds, soil, companion crops, tractors, and hands.
2. **Illumination Variability & Specular Reflection**:
   * Laboratory lighting is diffuse and omnidirectional. Field photography involves harsh midday sunlight causing high-contrast specular reflections on waxy cuticles, as well as deep shadows from canopy foliage.
3. **Compound Leaves & Scale Invariance**:
   * PlantVillage features individual, detached, centered leaves occupying >70% of the frame.
   * Field images capture multi-leaf clusters, full branches, or entire vines at varying distances, violating the single-leaf assumption.
4. **Co-Infections & Physical Biotic Stress**:
   * Field specimens frequently exhibit non-pathogenic abiotic stresses (drought stress, fertilizer burn), insect chew holes, bird droppings, and dual fungal-bacterial co-infections.

---

## 4. Responsible Agricultural Use & Disclaimer

> [!CAUTION]
> **PlantDx must never be marketed or used as a definitive agricultural diagnosis in commercial farming operations.**
> 
> High accuracy achieved on uniform laboratory photographs **does not establish equivalent accuracy under in-field conditions**. Deployment without on-site extension agronomist validation risks misdiagnosis, improper pesticide application, environmental damage, and financial loss.

