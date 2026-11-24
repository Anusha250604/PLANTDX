# PlantDx — Phase 2.1B Final Metric Verification Report
## Independent Technical Reconciliation: Model Parameters & Reduction Percentage

**Project:** PlantDx — Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Workspace:** `D:\codes\plant-disease-ai`  
**Report Date:** November 7, 2026  
**Document:** `docs/STAGE_2_PHASE_2.1B_FINAL_METRIC_VERIFICATION.md`  
**Phase:** Stage 2, Phase 2.1B (Final Metric Verification)  
**Verification Verdict:** **PASS — FULLY RECONCILED**  

---

## 1. Verification Objective

Perform a definitive, independent technical verification to resolve the parameter count discrepancy regarding the Baseline CNN model, where two conflicting values were identified in historical review:
- Earlier historical reference: `12,943,463` parameters
- Current repository reports: `12,943,334` parameters

The verification protocol mandates:
1. Identifying the authoritative parameter counts for both the Baseline CNN and EfficientNet-B0 using primary JSON artifacts, architecture metadata, and live Keras inspection of the saved model binaries.
2. Determining the mathematical and architectural origin of the conflicting historical numbers.
3. Recalculating the exact parameter reduction percentage without intermediate rounding.
4. Auditing all active documentation (`README.md`, `docs/`, `artifacts/`) for consistency.
5. Providing an authoritative technical verdict without modifying application code, datasets, model weights, or database contents.

---

## 2. Primary Sources & Files Inspected

The following primary model artifacts, configuration schemas, source codes, and documentation files were systematically audited:

### 2.1 Primary Model Binaries & Keras Load Inspections
* **`artifacts/baseline_cnn.keras`**: 155,371,395 bytes (148.12 MB). Loaded directly in TensorFlow 2.19 via Keras `models.load_model()` and inspected with `model.summary()`, `model.count_params()`, and layer-by-layer weight tensor evaluation.
* **`artifacts/efficientnet_b0.keras`**: 28,363,901 bytes (27.05 MB). Loaded directly in TensorFlow 2.19 and inspected via `model.count_params()`, `trainable_weights`, and `non_trainable_weights`.

### 2.2 Primary Evaluation & Metric Artifacts (Source of Truth)
* **`artifacts/model_comparison_summary.json`**: Primary comparative record generated during Phase 7.
* **`artifacts/baseline_cnn_metadata.json`**: Model architecture, hyperparameters, and parameter count metadata.
* **`artifacts/baseline_cnn_metrics.json`**: Test split evaluation metrics and parameter count.
* **`artifacts/efficientnet_b0_metadata.json`**: EfficientNet-B0 training metadata and parameter count.
* **`artifacts/efficientnet_b0_metrics.json`**: EfficientNet-B0 evaluation metrics and parameter count.
* **`artifacts/model_comparison.csv`**: Tabular metric export comparing baseline and transfer learning models.
* **`artifacts/PHASE_7_MODEL_EVALUATION_REPORT.md`**: Comprehensive Phase 7 model evaluation milestone report.

### 2.3 Machine Learning Source Code & Pipeline Tests
* **`ml/src/model.py`**: Model architecture construction functions (`build_baseline_cnn` and `build_efficientnet_b0`).
* **`ml/src/compare_models.py`**: Automated comparison script and table generators.
* **`ml/src/train.py`**: Training pipelines for both baseline and EfficientNet-B0 models.
* **`experiments/experiments_log.csv`**: Historical experiment tracking log.
* **`ml/tests/test_model_comparison.py`**: Automated unit tests asserting parameter integrity.

### 2.4 User-Facing & Project Documentation
* **`README.md`**: Primary root project documentation.
* **`docs/FINAL_INDEPENDENT_TECHNICAL_AUDIT_REPORT.md`**: Stage 1 technical closure audit.
* **`docs/STAGE_2_PHASE_2.1B_GITHUB_FOUNDATION_REPORT.md`**: Phase 2.1B GitHub foundation deliverable.
* **`docs/STAGE_2_PHASE_2.1B_CONSISTENCY_CHECK.md`**: Documentation consistency report.

---

## 3. Authoritative Baseline CNN Parameter Count

### 3.1 Live Keras Model Binary Inspection
Executing direct inspection on `artifacts/baseline_cnn.keras` yielded:
```text
Model: "Baseline_Simple_CNN"
┌─────────────────────────────────┬────────────────────────┬───────────────┐
│ Layer (type)                    │ Output Shape           │       Param # │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ input_image (InputLayer)        │ (None, 224, 224, 3)    │             0 │
│ conv1 (Conv2D)                  │ (None, 224, 224, 32)   │           896 │
│ pool1 (MaxPooling2D)            │ (None, 112, 112, 32)   │             0 │
│ conv2 (Conv2D)                  │ (None, 112, 112, 64)   │        18,496 │
│ pool2 (MaxPooling2D)            │ (None, 56, 56, 64)     │             0 │
│ conv3 (Conv2D)                  │ (None, 56, 56, 128)    │        73,856 │
│ pool3 (MaxPooling2D)            │ (None, 28, 28, 128)    │             0 │
│ flatten (Flatten)               │ (None, 100352)         │             0 │
│ dense1 (Dense)                  │ (None, 128)            │    12,845,184 │
│ dropout (Dropout)               │ (None, 128)            │             0 │
│ predictions (Dense)             │ (None, 38)             │         4,902 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total model params: 12,943,334 (49.37 MB)
 Trainable params: 12,943,334 (49.37 MB)
 Non-trainable params: 0 (0.00 B)
```

### 3.2 Analytical Mathematical Derivation
The architecture defined in `ml/src/model.py:build_baseline_cnn` yields:
1. **`conv1`**: $(3 \times 3 \times 3 \text{ weights} \times 32 \text{ filters}) + 32 \text{ biases} = 864 + 32 = \mathbf{896}$
2. **`conv2`**: $(3 \times 3 \times 32 \text{ weights} \times 64 \text{ filters}) + 64 \text{ biases} = 18,432 + 64 = \mathbf{18,496}$
3. **`conv3`**: $(3 \times 3 \times 64 \text{ weights} \times 128 \text{ filters}) + 128 \text{ biases} = 73,728 + 128 = \mathbf{73,856}$
4. **`flatten`**: $28 \times 28 \times 128 = \mathbf{100,352} \text{ features}$
5. **`dense1`**: $(100,352 \text{ inputs} \times 128 \text{ units}) + 128 \text{ biases} = 12,845,056 + 128 = \mathbf{12,845,184}$
6. **Subtotal Before Classification Head**:  
   $$896 + 18,496 + 73,856 + 12,845,184 = \mathbf{12,938,432} \text{ parameters}$$
7. **Classification Head (`predictions`) for $N = 38$ Classes**:  
   $$(128 \text{ inputs} \times 38 \text{ classes}) + 38 \text{ biases} = 4,864 + 38 = \mathbf{4,902} \text{ parameters}$$
8. **Authoritative Total Model Parameters**:  
   $$12,938,432 + 4,902 = \mathbf{12,943,334}$$

### 3.3 Authoritative Metric Summary
- **Baseline CNN Total Parameters**: **12,943,334**
- **Baseline CNN Trainable Parameters**: **12,943,334**
- **Baseline CNN Non-Trainable Parameters**: **0**

---

## 4. Authoritative EfficientNet-B0 Parameter Count

### 4.1 Live Keras Model Binary Inspection
Executing direct inspection on `artifacts/efficientnet_b0.keras` yielded:
```text
Model name: EfficientNetB0
Output shape: (None, 38)
Total model params: 4,098,249
Trainable params: 1,391,446
Non-trainable params: 2,706,803
```

### 4.2 Cross-Check Against Source-of-Truth Artifacts
* `artifacts/efficientnet_b0_metadata.json` (line 51): `"total_parameters": 4098249`
* `artifacts/efficientnet_b0_metrics.json` (line 13): `"num_parameters": 4098249`
* `artifacts/model_comparison_summary.json` (line 29): `"total_parameters": 4098249`
* `artifacts/model_comparison.csv` (line 3): `Parameters,12943334,4098249`

### 4.3 Authoritative Metric Summary
- **EfficientNet-B0 Total Model Parameters**: **4,098,249**
- **Stage 2 Fine-Tuned Trainable Parameters**: **1,391,446**
- **Stage 2 Frozen Backbone Parameters**: **2,706,803**

---

## 5. Parameter Reduction Calculation

Using the mathematically authoritative values:
* $\text{Baseline CNN Total Parameters } (P_{\text{base}}) = \mathbf{12,943,334}$
* $\text{EfficientNet-B0 Total Parameters } (P_{\text{eff}}) = \mathbf{4,098,249}$

### 5.1 Absolute Parameter Difference
$$\Delta P = P_{\text{base}} - P_{\text{eff}} = 12,943,334 - 4,098,249 = \mathbf{8,845,085}$$

*(Matches `"parameter_difference": -8845085` in `artifacts/model_comparison_summary.json` exactly).*

### 5.2 Percentage Parameter Reduction
$$\text{Reduction (\%)} = \left(\frac{P_{\text{base}} - P_{\text{eff}}}{P_{\text{base}}}\right) \times 100\% = \left(\frac{8,845,085}{12,943,334}\right) \times 100\%$$

$$\text{Exact Value} = 68.33698711488057\dots\%$$

Rounding to two decimal places:
$$\mathbf{68.34\%}$$

### 5.3 Comparison Against Documented Percentage
* **Documented Value Across Repository**: **68.34%**
* **Recalculated Value**: **68.34%**
* **Status**: **100% Mathematically Exact Agreement**. No correction required.

---

## 6. Origin of the Conflicting Historical Value (`12,943,463`)

### 6.1 Mathematical Root Cause
Recall the parameter formula for the Baseline CNN architecture as a function of the number of classes $N$:
$$P_{\text{total}}(N) = 12,938,432 + 129 \times N$$

Evaluating for $N = 38$ vs $N = 39$:
* For $N = \mathbf{38}$ classes (authoritative PlantVillage taxonomy):
  $$P_{\text{total}}(38) = 12,938,432 + 129 \times 38 = 12,938,432 + 4,902 = \mathbf{12,943,334}$$
* For $N = \mathbf{39}$ classes:
  $$P_{\text{total}}(39) = 12,938,432 + 129 \times 39 = 12,938,432 + 5,031 = \mathbf{12,943,463}$$

$$\Delta = 12,943,463 - 12,943,334 = \mathbf{129} \text{ parameters} = (128 \text{ weights} + 1 \text{ bias for } 1 \text{ class})$$

### 6.2 Empirical Evidence in Code & Experiment Logs
The historical number `12,943,463` stems directly from an early Phase 5 exploratory trial where 39 directories existed in the raw dataset extraction before removing an extraneous background directory:
1. **`experiments/experiments_log.csv` (line 3)**:
   ```csv
   EXP_BASELINE_CNN_20261002_201919,...,0.8707,...,5024.84,Phase 5 Baseline CNN on 39 classes (3 epochs completed)
   ```
2. **`ml/src/train.py` (line 478)**:
   ```python
   "notes": f"Phase 5 Baseline CNN on 39 classes ({epochs_completed} epochs completed)"
   ```

When the dataset was formalized to the clean 38-class PlantVillage taxonomy, the final model binary `artifacts/baseline_cnn.keras` was compiled and saved with $N = 38$ outputs, yielding **12,943,334** parameters.

---

## 7. Documentation Consistency Findings

An exhaustive audit was conducted across all files in `docs/`, `artifacts/`, `ml/`, and `README.md`:

| File | Parameter Value Found | Status | Notes |
|:--- | :---: | :---: |:--- |
| `artifacts/model_comparison_summary.json` (line 17) | `12943334` | **Authoritative** | Source-of-truth JSON artifact |
| `artifacts/baseline_cnn_metadata.json` (line 51) | `12943334` | **Authoritative** | Source-of-truth metadata artifact |
| `artifacts/baseline_cnn_metrics.json` (line 13) | `12943334` | **Authoritative** | Source-of-truth evaluation metrics |
| `artifacts/model_comparison.csv` (line 3) | `12943334` | **Authoritative** | Comparative CSV artifact |
| `artifacts/PHASE_7_MODEL_EVALUATION_REPORT.md` | `12,943,334` | Consistent | Documented in 5 tables and narrative sections |
| `ml/src/compare_models.py` | `12943334` | Consistent | Default fallback and table generators |
| `ml/tests/test_model_comparison.py` (lines 57, 102) | `12943334` | Consistent | Unit test assertion passes 100% |
| `README.md` (lines 226, 297) | `12,943,334` | Consistent | Aligns with source-of-truth |
| `docs/FINAL_INDEPENDENT_TECHNICAL_AUDIT_REPORT.md` | `12,943,334` | Consistent | Stage 1 audit report lines 26 and 268 |
| `docs/STAGE_2_PHASE_2.1B_GITHUB_FOUNDATION_REPORT.md` | `12.94M` | Consistent | Rounded narrative summary |
| `docs/STAGE_2_PHASE_2.1B_CONSISTENCY_CHECK.md` (line 181)| `12,943,334` | Consistent | Consistency check report |

### Key Finding:
Zero occurrences of `12,943,463` exist in any active repository documentation or JSON artifacts. All active project documentation is already **100% mutually consistent** on `12,943,334`.

---

## 8. Corrections Made

Because all current files in the repository (`README.md`, `docs/`, and `artifacts/`) already document the authoritative value `12,943,334` and the exact reduction percentage `68.34%`:
* **Zero corrections to `README.md` were necessary.**
* **Zero corrections to existing milestone reports were necessary.**
* **This report (`docs/STAGE_2_PHASE_2.1B_FINAL_METRIC_VERIFICATION.md`) was created to formally record the investigation and mathematical derivation.**

---

## 9. Remaining Limitations or Discrepancies

* **None.**
* The source of `12,943,463` has been mathematically and historically accounted for as the 39-class configuration ($12,938,432 + 129 \times 39$).
* The actual deployed baseline model on disk (`artifacts/baseline_cnn.keras`) has been loaded, evaluated, and confirmed to contain exactly **12,943,334** total and trainable parameters for the 38-class taxonomy.

---

## 10. Final Verification Verdict

### **PASS — FULLY RECONCILED**

1. The authoritative Baseline CNN parameter count is **12,943,334** (trainable: 12,943,334; non-trainable: 0).
2. The authoritative EfficientNet-B0 parameter count is **4,098,249** (trainable: 1,391,446; non-trainable: 2,706,803).
3. The absolute difference is **8,845,085 parameters**.
4. The exact parameter reduction is **68.34%** ($68.336987\dots\%$).
5. All current repository artifacts, code assertions, test suites, and documentation agree with 100% mathematical precision.

