# Dataset Specification & Preparation Guide (Phases 2 & 3)

This document provides complete architectural and operational guidelines for preparing, validating, splitting, and preprocessing the agricultural datasets used in this project.

---

## 1. Dataset Overview
The project incorporates two distinct computer vision datasets to train and realistically benchmark deep learning architectures for foliar disease identification:

* **PlantVillage**: Used exclusively for model development, training, validation, and internal testing.
* **PlantDoc**: An independent external evaluation dataset kept strictly isolated to benchmark cross-dataset generalization under natural field conditions.

No sample counts are fabricated in this specification; all counts are computed dynamically from actual storage upon dataset ingestion.

---

## 2. PlantVillage Purpose
* **Role**: Primary development dataset for training CNN / Transfer Learning models (EfficientNet-B0 / Custom CNN).
* **Characteristics**: High-resolution leaf imagery captured in controlled laboratory settings with uniform neutral backgrounds.
* **Objective**: Enables the model to learn fine-grained visual representations of foliar lesions, chlorosis, necrosis, rust pustules, and fungal growth patterns with minimal background noise.

---

## 3. PlantDoc Purpose
* **Role**: Secondary external generalization evaluation dataset.
* **Separation Rule**: **PlantDoc is NEVER mixed or merged into the PlantVillage training or validation splits.**
* **Characteristics**: Leaves photographed *in situ* under unstructured real-world conditions (ambient sunlight, complex canopies, background soil, shadows, insect damage, occlusions).
* **Objective**: Provides an empirical evaluation of the laboratory-to-field domain shift, exposing real-world failure modes and generalization degradation.

---

## 4. Dataset Directory Structure
Datasets must be organized according to the following layout under `data/`:

```
data/
├── plantvillage/
│   ├── raw/                  <-- User places uncompressed PlantVillage class folders here
│   │   ├── <Class_1>/
│   │   ├── <Class_2>/
│   │   └── ...
│   ├── processed/            <-- Reserved for standardized / processed artifacts
│   └── splits/               <-- Generated train, validation, and test partitions
│       ├── train/
│       │   ├── <Class_1>/
│       │   └── ...
│       ├── validation/
│       │   ├── <Class_1>/
│       │   └── ...
│       └── test/
│           ├── <Class_1>/
│           └── ...
│
└── plantdoc/
    ├── raw/                  <-- User places external PlantDoc dataset here
    ├── processed/            <-- Reserved for preprocessed PlantDoc evaluation images
    └── evaluation/           <-- Evaluation split mappings and benchmark outputs
```

---

## 5. Class Discovery Method
* **Dynamic Inspection**: The system dynamically scans the `data/plantvillage/raw/` directory at runtime using `ml.src.dataset.DatasetDiscovery`.
* **Zero Hardcoding**: Class names are inferred directly from folder names, allowing arbitrary subsets or complete 38-class sets without code modification.
* **Output Serialization**: The discovered class names are verified and exported to `artifacts/class_names.json` in the standard schema:
  ```json
  {
      "classes": [
          "actual_class_1",
          "actual_class_2"
      ]
  }
  ```
* **Missing Dataset Handling**: If the directory is absent or empty, the system raises a clear prompt:
  `"PlantVillage dataset not found. Please place the dataset in the configured data directory."`

---

## 6. Image Validation
All images undergo rigorous verification in `ml.src.preprocessing.validate_image_collection()` prior to splitting or training:
1. **File Existence**: Verifies that the path resolves to an accessible file.
2. **File Extension**: Validates that files possess supported extensions (`.jpg`, `.jpeg`, `.png`, `.webp`).
3. **Integrity & Decoding**: Attempts PIL image decoding to catch truncated or corrupted headers/payloads.
4. **Valid Dimensions**: Ensures width > 0 and height > 0.
5. **RGB Conversion**: Tests conversion to 3-channel RGB (e.g. handling RGBA, grayscale, or CMYK modes).
6. **No Silent Deletion**: Corrupted or unsupported files are flagged and logged to `ml/reports/dataset_report.json` without modifying disk contents.

---

## 7. Duplicate Checking
To ensure data quality, `ml.src.duplicate_detection.detect_duplicates()` performs MD5 hashing across all image files:
* Streams file bytes in 64 KB blocks to handle large volumes with low memory overhead.
* Groups identical images sharing matching MD5 hashes.
* Outputs `ml/reports/duplicate_report.json` recording total images scanned, unique count, duplicate groups, and duplicate file paths.
* Does not automatically delete duplicates, leaving original data intact for auditing.

---

## 8. Train / Validation / Test Split
Dataset partitioning is managed by `ml.src.create_splits.py`:
* **Default Split Proportions**:
  * **Train**: 70% (`TRAIN_RATIO = 0.70`)
  * **Validation**: 15% (`VALIDATION_RATIO = 0.15`)
  * **Test**: 15% (`TEST_RATIO = 0.15`)
* **Stratification**: Splitting is executed on a per-class basis, ensuring each pathological category maintains exact class representation across all three splits.
* **Directory Layout**: Each split folder under `data/plantvillage/splits/{train,validation,test}/` contains subdirectories corresponding only to actual discovered classes.
* **Statistics Output**: Partition counts, percentages, and class-level distributions are recorded in `ml/reports/split_statistics.json`.

---

## 9. Data Leakage Prevention
Standard random shuffling risks assigning identical duplicate images to both train and validation/test sets, resulting in inflated performance metrics.

Our splitting pipeline prevents leakage as follows:
* Duplicate images sharing identical content hashes are clustered into unified atomic groups.
* The splitting algorithm allocates entire duplicate groups into a **single split partition** (e.g. all instances go to train, or all to test).
* No duplicate group crosses partition boundaries, preventing memorization leakage during evaluation.

---

## 10. Reproducibility
* **Deterministic Seeds**: Splitting uses a fixed seed (`RANDOM_SEED = 42` by default), configurable via the `RANDOM_SEED` environment variable or CLI argument `--seed`.
* **Derived Class Seeds**: Each class receives a deterministic pseudo-random sequence (`seed + index * 31`), ensuring exact bitwise reproduction of splits across independent runs and operating systems.
* **Recorded Parameters**: The active random seed and split ratios are recorded alongside the split counts in `ml/reports/split_statistics.json`.

---

## 11. Dataset Limitations
1. **Background Artifacts in PlantVillage**: Standardized neutral backgrounds do not capture real soil, irrigation tubes, weeds, or varying ground covers.
2. **Lighting Homogeneity**: Controlled illumination lacks the dynamic shadows, lens flare, and exposure variation of outdoor field conditions.
3. **Single Leaf Focus**: PlantVillage images primarily feature excised single leaves, whereas practical agricultural diagnostics require analyzing whole plants, stems, and multi-leaf clusters.
4. **Resolution Disparity**: Images captured on laboratory flatbeds or macro lenses may differ substantially in optical resolution and sensor noise compared to farmer mobile devices.
5. **Class Imbalance**: Natural occurrences of specific diseases produce varying class sizes; stratification mitigates but does not eliminate natural frequency disparities.

---

## 12. Image Preprocessing & Data Augmentation (Phase 3)

### Image Resizing & Standardization
* **Configurable Dimensions**: Default dimensions are $224 \times 224 \times 3$ (`IMAGE_HEIGHT = 224`, `IMAGE_WIDTH = 224`), defined centrally in `ml/src/config.py`.
* **Bilinear Interpolation**: Uniform resizing preserves leaf margin geometry and fine lesion borders.
* **RGB Conversion**: Any single-channel grayscale or 4-channel RGBA input is systematically converted to standard 3-channel RGB before array transformation.

### Pixel Normalization Policies
Normalizing pixel values prevents gradient explosions and ensures numerical stability:
1. **Baseline CNN**:
   * Scales integer pixel intensities $[0, 255]$ linearly to $[0.0, 1.0]$ via $x / 255.0$.
2. **EfficientNet-B0**:
   * Utilizes `tf.keras.applications.efficientnet.preprocess_input`.
   * Operates on float32 inputs in range $[0.0, 255.0]$ and leverages EfficientNet's internal normalization logic to prevent incompatible double-scaling.

### Training Augmentation Pipeline
* **Purpose**: Prevents overfitting to laboratory camera setups, forcing networks to learn invariant spatial features rather than fixed leaf coordinates.
* **Biologically Realistic Transformations**:
  * **Random Horizontal Flip**: Leaves naturally exhibit bilateral symmetry; mirroring preserves pathological meaning.
  * **Small Rotation** ($\pm 5\%$, `ROTATION_FACTOR = 0.05`): Emulates natural handheld camera angles while keeping lesions within the field of view.
  * **Random Zoom** ($\pm 10\%$, `ZOOM_FACTOR = 0.10`): Simulates varying focal distances without excessively cropping necrotic spots.
  * **Small Translation** ($\pm 5\%$, `TRANSLATION_FACTOR = 0.05`): Simulates off-center framing.
  * **Subtle Contrast** ($\pm 10\%$, `CONTRAST_FACTOR = 0.10`): Accounts for natural sunlight and cloud cover fluctuations.
* **Prohibited Distortions**:
  * *Vertical Flipping*: Leaves do not naturally grow upside down; inverted gravity cues degrade semantic realism.
  * *Extreme Hue/Color Shifts*: Leaf chlorosis (yellowing), necrosis (browning), and pustules (orange/black) are direct diagnostic criteria. Heavy color jitter alters disease pathology.
  * *Aggressive Warping/Shearing*: Alters leaf margin shapes and introduces artificial distortions.

### Validation & Test Preprocessing Policy
* **Strict Prohibition of Random Augmentation**: Validation and test sets are **never** subjected to stochastic transformations.
* **Rationale**: Evaluation metrics (loss, accuracy, F1-score) must be reproducible, unbiased, and represent exact ground-truth imagery.

### Inference Preprocessing Pipeline
* Implemented in `ml.src.preprocessing.preprocess_for_inference()`:
  $$\text{Input Image} \xrightarrow{\text{Validate}} \text{RGB} \xrightarrow{\text{Resize}} \text{Array (float32)} \xrightarrow{\text{Model Normalization}} \text{Add Batch Dim} \rightarrow (1, 224, 224, 3)$$
* Fully reusable across local CLI tools, test suites, and future FastAPI web endpoints.

### High-Throughput TensorFlow Dataset Pipelines
* Defined in `ml.src.dataset.create_train_dataset()`, `create_validation_dataset()`, and `create_test_dataset()`:
  * **Class Consistency**: Reads `artifacts/class_names.json` to lock in class indices across all splits.
  * **Memory Optimization**: Employs `dataset.prefetch(tf.data.AUTOTUNE)` and optional caching.
  * **Google Colab Ready**: Cross-platform path handling using `pathlib.Path` ensures seamless GPU execution on Linux and cloud environments.
  * **Optional Class Weights**: `compute_class_weights_from_split()` computes balanced inverse-frequency weights via `sklearn.utils.class_weight` to address class imbalances when enabled (`USE_CLASS_WEIGHTS = true`).

---

## 13. Exploratory Data Analysis (EDA) (Phase 4)

### Purpose of Exploratory Data Analysis
Prior to model training, exploratory analysis of the dataset is necessary to:
1. Identify dataset health and empirical distributions without subjective assumptions.
2. Quantify class imbalance to decide whether weighting, resampling, or focal loss is required.
3. Validate spatial resolutions to ensure resizing does not cause unrecoverable aspect ratio distortion.
4. Flag corrupted, degraded, or duplicate images to safeguard training stability and prevent data leakage.
5. Provide baseline summary statistics for academic research papers and project defenses.

### Class Distribution & Frequency
* **Dynamic Auditing**: Enumerable dynamically via `ml/src/eda.py` which produces `ml/reports/class_distribution.png`.
* **Zero Fabrication**: All counts are derived directly from directory inspection. No synthetic frequencies are assumed.

### Image Dimensions & Aspect Ratios
* **Empirical Resolution**: Evaluated across thousands of samples, calculating minimum, maximum, mean dimensions, and most common formats.
* **Standardization Output**: Logged in `ml/reports/image_dimensions.json` and plotted in `ml/reports/image_dimensions.png`.
* **Pipeline Impact**: Bilinear resizing uniformly standardizes arbitrary inputs to $224 \times 224$ pixels, preserving aspect characteristics while maintaining compatibility with convolutional receptive fields.

### Image Format & Quality Screening
* **Format Audit**: Categorizes counts of `.jpg`, `.jpeg`, `.png`, and `.webp`, exported to `ml/reports/image_formats.png`.
* **Integrity Checks**: Audits the dataset for:
  - Decodability errors and truncated JPEG streams.
  - Sub-resolution thumbnails ($<64\text{px}$).
  - Extreme aspect ratios ($>2.5$ or $<0.4$).
  - Non-RGB color modes (Grayscale `'L'`, RGBA, CMYK).
* All quality observations are serialized to `ml/reports/image_quality_report.json` without altering source files.

### Duplicate Clustering & Leakage Mitigation
* Leverages streaming MD5 hashes to identify identical file copies.
* Quantifies exact duplicate groups and ensures identical copies remain grouped into the same partition split (`ml/reports/duplicate_report.json`).

### Class Imbalance Analysis & Metrics
* Computes:
  - Largest vs smallest class size and the **Imbalance Ratio** ($\text{Max} / \text{Min}$).
  - Gini inequality coefficient across class frequencies.
  - Guidance on activating `USE_CLASS_WEIGHTS` or focal loss if severe skew exists.
* Results are archived in `ml/reports/class_imbalance.json`.

### Train / Validation / Test Verification
* Confirms actual partition sizes against configured targets (70% / 15% / 15%) in `ml/reports/split_distribution.png`.
* Generates per-class stacked partition representations in `ml/reports/per_class_split_distribution.png` to confirm stratification.

### Influence of EDA Findings on Model Development
1. **Input Shape Alignment**: Confirms that $224 \times 224 \times 3$ is optimal without downsampling artifacts.
2. **Channel Statistics**: RGB mean and standard deviation inform normalization and transfer learning weights.
3. **Loss Function Design**: If the imbalance ratio exceeds $3.0\times$, class weights or targeted minority augmentation are recommended during training.
4. **Generalization Safeguards**: Isolation of PlantDoc ensures evaluation reflects true field performance.
