# PlantDx Production Model Artifacts

This directory contains the production deep learning model weights, serialized class taxonomy, and metadata for PlantDx.

## Production Artifact Inventory

| File | Exact Size | Role | Version Control Status |
|---|---|---|---|
| `efficientnet_b0.keras` | 28,363,901 bytes (~27.05 MiB) | Primary inference model (EfficientNet-B0 transfer learning, 38 classes) | Distributed via GitHub Releases (Excluded from Git) |
| `class_names.json` | 1.60 KB | Verified 38-class index-to-label mapping dictionary | Tracked directly in Git |
| `efficientnet_b0_metadata.json` | 2.55 KB | Training configuration, hyperparameters, and test benchmarks | Tracked directly in Git |
| `baseline_cnn.keras` | 155.37 MB | Baseline CNN model (educational comparison, not used in live API) | Excluded by `.gitignore` |
| `efficientnet_b0_stage1.keras` | 17.62 MB | Intermediate frozen-backbone training checkpoint | Excluded by `.gitignore` |

---

## Authoritative Model Checksum & Specifications

* **Authoritative Artifact**: `artifacts/efficientnet_b0.keras`
* **File Size**: `28,363,901 bytes` (27.05 MiB binary, 28.36 MB decimal)
* **Cryptographic Hash (SHA-256)**:
  ```text
  e3aea36ff33483cda579d62d2619f9e2908cebe74fbb824decf54e22a7ab8353
  ```
* **Architecture**: EfficientNet-B0 (Transfer Learning with Top Classification Head, 4,098,249 parameters)
* **Input Resolution**: $224 \times 224 \times 3$ RGB
* **Output Dimension**: 38 classes (PlantVillage taxonomy)
* **Target Convolutional Layer**: `top_conv`

---

## Model Distribution & Acquisition Procedure

To maintain a clean, lightweight Git repository under 20 MB and eliminate Git repository bloat, heavy model binaries are excluded from Git history and distributed via **GitHub Releases**.

> [!NOTE]
> **Release Availability Notice**: The model is attached to official releases on GitHub. The release tag `<release-tag>` (e.g., `v1.0.0`) in the examples below is illustrative; please replace it with the actual published tag. The release has not yet been published.

### Method 1: Automated Download Utility (Recommended)

The repository provides an automated, standard-library Python utility that retrieves the asset, streams the download into a temporary file, and verifies its cryptographic SHA-256 checksum:

```powershell
# For public releases:
python scripts/download_model.py --tag <release-tag>

# For private repository access (provide GitHub Personal Access Token):
# On Windows PowerShell:
$env:GH_TOKEN = "your_personal_access_token"
python scripts/download_model.py --tag <release-tag>

# On Linux/macOS:
export GH_TOKEN="your_personal_access_token"
python scripts/download_model.py --tag <release-tag>
```

### Method 2: Manual Download from GitHub Releases

1. Navigate to the repository's **Releases** tab:
   `https://github.com/Anusha250604/PLANTDX/releases`
2. Download `efficientnet_b0.keras` from the latest release assets.
3. Place the downloaded file into this directory:
   `plant-disease-ai/artifacts/efficientnet_b0.keras`
4. (Optional) Verify SHA-256 integrity:
   ```powershell
   Get-FileHash -Path artifacts/efficientnet_b0.keras -Algorithm SHA256
   # Must match: e3aea36ff33483cda579d62d2619f9e2908cebe74fbb824decf54e22a7ab8353
   ```

### Optional Alternative: Git Large File Storage (Git LFS)

For development environments requiring Git LFS tracking, `.gitattributes` defines LFS filters for `*.keras`. If you choose to track model binaries through Git LFS, add an unignore exception in `.gitignore` (`!artifacts/efficientnet_b0.keras`) and use `git lfs pull`. Note that Git LFS is entirely optional and not required when using the GitHub Releases workflow.

---

## Empirical Benchmark Performance

* **Dataset**: PlantVillage (54,305 controlled foliar images across 38 classes)
* **Partitions**: Train (70% / 38,012), Validation (15% / 8,146), Test (15% / 8,147)
* **Test Accuracy**: **95.69%**
* **Macro F1-Score**: **94.60%**
* **Weighted F1-Score**: **95.65%**
* **Total Parameters**: 4,098,249
* **Input Resolution**: 224 × 224 RGB

> **In-The-Wild Domain Gap Notice**: On the external natural field dataset (PlantDoc, 2,578 specimens), the model achieves **21.49% Top-1 Accuracy** and **40.92% Top-3 Accuracy**. This empirical gap demonstrates the difference between controlled laboratory conditions and natural agricultural environments with complex backgrounds, co-infections, and variable lighting.

---

## Dataset Licensing & Attribution

* **PlantVillage Dataset**: Released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
  * Citation: Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060.
* **PlantDoc Dataset**: Released for academic and research benchmarking.
  * Citation: Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: a dataset for collaborative computer vision in agriculture*. CoDS-COMAD 2020.
