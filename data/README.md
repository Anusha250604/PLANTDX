# PlantDx Datasets Directory

This directory defines the storage layout and partition structures for training, validation, and evaluation datasets.

> [!IMPORTANT]
> **Repository Exclusion Notice**: Raw datasets (totaling over 4.4 GB and 56,000+ files) are **strictly excluded from Git tracking** via `.gitignore` to maintain a lightweight, reproducible repository and avoid exceeding GitHub storage limits. Developers running the web application or inference API **do not need to download these datasets**; only the pre-trained model artifact (`artifacts/efficientnet_b0.keras`) is required.

---

## 1. Datasets Overview & Academic Attribution

### 1.1 Primary Benchmark: PlantVillage (Controlled Laboratory Images)
* **Role**: Primary development, training, validation, and internal testing corpus.
* **Verified Project Dataset**: **54,305 images** across **38 classes** (14 host crop species: 26 disease classes, 12 healthy baseline classes).
* **Partitions**: Train (70% / 38,012), Validation (15% / 8,146), Test (15% / 8,147).
* **Imaging Context**: Single detached leaves photographed against uniform, neutral laboratory staging sheets under controlled illumination.
* **Authoritative Sources**:
  * Original Release: Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv preprint [arXiv:1511.08060](https://arxiv.org/abs/1511.08060).
  * Mendeley Data: [doi:10.17632/tywbtsjrjv.1](https://data.mendeley.com/datasets/tywbtsjrjv/1)
  * Kaggle Mirror: [emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease)
  * GitHub Reference: [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
* **Licensing**: Released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
  * *Redistribution Caveat*: While CC BY 4.0 permits redistribution with attribution, raw image archives are excluded from Git history as a software engineering best practice to prevent repository bloat.

### 1.2 External Field Generalization: PlantDoc (In-The-Wild Natural Images)
* **Role**: Blind external evaluation dataset kept strictly isolated to benchmark the laboratory-to-field domain shift.
* **Verified Project Dataset**: **2,578 images** across **28 mapped crop disease classes**.
* **Imaging Context**: Uncontrolled agricultural field photography captured on handheld smartphones under variable sunlight, complex leaf canopies, shadows, background soil, and insect damage.
* **Authoritative Source**:
  * Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: a dataset for collaborative computer vision in agriculture*. In *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD*, pp. 249–256. [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196).
  * Official GitHub Repository: [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset)
* **Licensing & Copyright Caveats**:
  * Released for academic research and computer vision benchmarking.
  * **Redistribution Distinction**: Academic citation does **not** grant blanket commercial or third-party redistribution rights. Images sourced from web platforms (such as Flickr) may carry varying individual copyright licenses. This repository does **not** redistribute PlantDoc images; researchers must obtain them directly from the original authors' repository.

---

## 2. Expected Local Directory Layout

To reproduce model training or offline evaluation, download the datasets from the official sources above and organize them into the following directory structure:

```text
data/
├── plantvillage/
│   ├── raw/                  <-- Place uncompressed 38 PlantVillage class folders here
│   │   ├── Apple___Apple_scab/
│   │   ├── Apple___Black_rot/
│   │   └── ... (38 total classes)
│   ├── processed/            <-- Reserved for standardized / processed artifacts
│   └── splits/               <-- Generated train, validation, and test partitions
│       ├── train/
│       ├── validation/
│       └── test/
│
└── plantdoc/
    ├── raw/                  <-- Place uncompressed PlantDoc class folders here
    │   ├── Apple leaf/
    │   ├── Apple Scab Leaf/
    │   └── ... (28 evaluation classes)
    ├── processed/            <-- Reserved for preprocessed PlantDoc images
    └── evaluation/           <-- Metric summaries and confusion matrices
```

---

## 3. Dataset Partitioning & Split Generation

Once raw PlantVillage class folders are in place, deterministically generate the stratified 70% Train / 15% Validation / 15% Test partitions (governed by random seed `42` with MD5 duplicate clustering to prevent data leakage):

```powershell
# From project root:
python ml/src/create_splits.py
```

Partition statistics and class distributions will be logged to `ml/reports/split_statistics.json`. Detailed empirical EDA metrics are documented in [`docs/DATASET_DOCUMENTATION.md`](../docs/DATASET_DOCUMENTATION.md).
