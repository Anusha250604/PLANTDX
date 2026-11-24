# Phase 11 — Database & Disease Information Completion Report

**Project:** Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Scope:** Complete and strengthen the database and disease-information layer for all 38 EfficientNetB0 model classes without hallucinated or fabricated agricultural claims.  
**Execution Date:** October 2026  
**Status:** COMPLETE  

---

## 1. Objective

Phase 11 connects the deep learning inference engine (38 classes from PlantVillage) with an authoritative, traceable, and deterministic relational database layer (`disease_information` table in SQLite `plant_disease.db`).

Prior to Phase 11, only 22 botanical profiles were curated, leaving 16 classes without structured database representations. Phase 11 achieves complete 38-class coverage, strictly enforcing the **Data Integrity Rule**:
- **Zero Fabrication**: No symptoms, chemical dosages, pesticides, or biological mechanisms were invented.
- **Traceable Attribution**: Curated profiles are directly linked to authoritative agricultural institutions (USDA ARS, University Agricultural Extensions: Cornell, UC IPM, Penn State, Purdue, Ohio State, Florida IFAS, Wisconsin-Madison, Michigan State, North Carolina State, Clemson, Iowa State).
- **Explicit Healthy Class Handling**: 12 healthy plant categories are explicitly modeled (`is_healthy: True`), returning cultural sanitation and routine scouting advice rather than false pathology descriptions.
- **Graceful Educational Fallback**: Classes without verified pathological details return `information_available: False` and a safe educational disclaimer rather than placeholder fluff.

---

## 2. Database Schema

The database is built on SQLite with SQLAlchemy ORM models defined in [`backend/app/db/models.py`](file:///d:/codes/plant-disease-ai/backend/app/db/models.py). The `disease_information` table was extended safely and non-destructively:

| Column Name | Type | Constraints / Attributes | Description |
| :--- | :--- | :--- | :--- |
| `id` | INTEGER | PRIMARY KEY, AUTOINCREMENT | Unique row identifier |
| `model_class_name` | VARCHAR(128) | UNIQUE, INDEX, NOT NULL | Exact PlantVillage model class token |
| `display_name` | VARCHAR(128) | NULLABLE | Human-readable normalized label |
| `plant_name` | VARCHAR(100) | INDEX, NOT NULL | Common crop/host name |
| `disease_name` | VARCHAR(100) | INDEX, NOT NULL | Disease pathology name or "Healthy" |
| `is_healthy` | BOOLEAN | NOT NULL, DEFAULT False | Flag denoting non-pathological foliage |
| `information_available` | BOOLEAN | NOT NULL, DEFAULT True | Availability indicator for verified data |
| `description` | TEXT | NOT NULL | Causal organism, biology, and etiology |
| `symptoms` | TEXT | NOT NULL | Foliar visual diagnosis criteria |
| `general_management` | TEXT | NOT NULL | Cultural, biological, and agronomic management |
| `prevention` | TEXT | NOT NULL | Preventive field sanitation and crop rotation |
| `source` | VARCHAR(255) | NULLABLE | Citing institution or extension service |
| `source_url` | VARCHAR(512) | NULLABLE | Verified reference URL |
| `created_at` | DATETIME | NOT NULL, DEFAULT UTC | Timestamp of record creation |
| `updated_at` | DATETIME | NOT NULL, DEFAULT UTC | Timestamp of latest record modification |

An alias property `.management` routes directly to `general_management` for API/schema compatibility.

---

## 3. Model-Class Mapping & Inventory

The authoritative list of classes originates from [`artifacts/class_names.json`](file:///d:/codes/plant-disease-ai/artifacts/class_names.json), generated from the 38 PlantVillage training partitions:

```
Total Classes: 38
├── Diseased / Pest Classes: 26 (Causal agents: Fungi, Bacteria, Viruses, Mites)
└── Healthy Plant Classes:   12 (Cultivated host crops with no visible pathology)
```

### Complete Class Mapping Table

| Index | Model Class Name | Crop | Pathology Status | Is Healthy | Info Available | Primary Reference Source |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 0 | `Apple___Apple_scab` | Apple | Apple Scab (*Venturia inaequalis*) | False | True | Cornell Univ Extension / Penn State |
| 1 | `Apple___Black_rot` | Apple | Black Rot (*Botryosphaeria obtusa*) | False | True | Penn State Extension Fruit Pathology |
| 2 | `Apple___Cedar_apple_rust` | Apple | Cedar Apple Rust (*Gymnosporangium*) | False | True | Purdue University Extension |
| 3 | `Apple___healthy` | Apple | Healthy Foliage | True | True | Univ Extension GAP Guidelines |
| 4 | `Blueberry___healthy` | Blueberry | Healthy Foliage | True | True | Michigan State Univ / NC State |
| 5 | `Cherry_(including_sour)___Powdery_mildew` | Cherry | Powdery Mildew (*Podosphaera*) | False | True | Washington State Univ / UC IPM |
| 6 | `Cherry_(including_sour)___healthy` | Cherry | Healthy Foliage | True | True | Univ Extension Fruit Production |
| 7 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | Corn | Gray Leaf Spot (*Cercospora zeae-maydis*) | False | True | Iowa State Univ Extension / Purdue |
| 8 | `Corn_(maize)___Common_rust_` | Corn | Common Rust (*Puccinia sorghi*) | False | True | Purdue University Extension Corn IPM |
| 9 | `Corn_(maize)___Northern_Leaf_Blight` | Corn | Northern Corn Leaf Blight (*Exserohilum*) | False | True | University of Illinois Extension / USDA |
| 10 | `Corn_(maize)___healthy` | Corn | Healthy Foliage | True | True | Iowa State Univ Extension Field Crop Guide |
| 11 | `Grape___Black_rot` | Grape | Black Rot (*Guignardia bidwellii*) | False | True | Ohio State Univ Extension / Cornell |
| 12 | `Grape___Esca_(Black_Measles)` | Grape | Esca / Black Measles (*Phaeoacremonium*) | False | True | UC IPM Pest Management Guidelines |
| 13 | `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | Grape | Leaf Blight (*Pseudocercospora cladosporioides*) | False | True | Penn State Extension / UC IPM |
| 14 | `Grape___healthy` | Grape | Healthy Foliage | True | True | Cornell Viticulture Extension Guidelines |
| 15 | `Orange___Haunglongbing_(Citrus_greening)` | Orange | Huanglongbing / Citrus Greening (*Candidatus*) | False | True | USDA APHIS / Univ of Florida IFAS |
| 16 | `Peach___Bacterial_spot` | Peach | Bacterial Spot (*Xanthomonas arboricola*) | False | True | NC State Extension / Clemson Extension |
| 17 | `Peach___healthy` | Peach | Healthy Foliage | True | True | Penn State Extension Stone Fruit Guide |
| 18 | `Pepper,_bell___Bacterial_spot` | Pepper, bell | Bacterial Spot (*Xanthomonas euvesicatoria*) | False | True | Univ of Florida IFAS / Cornell Vegetable MD |
| 19 | `Pepper,_bell___healthy` | Pepper, bell | Healthy Foliage | True | True | Purdue Extension Commercial Vegetable Guide |
| 20 | `Potato___Early_blight` | Potato | Early Blight (*Alternaria solani*) | False | True | Univ of Wisconsin-Madison Extension / USDA ARS |
| 21 | `Potato___Late_blight` | Potato | Late Blight (*Phytophthora infestans*) | False | True | Cornell University Late Blight Program / USDA |
| 22 | `Potato___healthy` | Potato | Healthy Foliage | True | True | Univ of Idaho Extension Potato Production |
| 23 | `Raspberry___healthy` | Raspberry | Healthy Foliage | True | True | Cornell Small Fruit Extension / Penn State |
| 24 | `Soybean___healthy` | Soybean | Healthy Foliage | True | True | Iowa State Univ Extension / Crop Protection Network |
| 25 | `Squash___Powdery_mildew` | Squash | Powdery Mildew (*Podosphaera xanthii*) | False | True | Cornell Vegetable MD / Univ of Minnesota Extension |
| 26 | `Strawberry___Leaf_scorch` | Strawberry | Leaf Scorch (*Diplocarpon earlianum*) | False | True | Ohio State Univ Extension / UC IPM |
| 27 | `Strawberry___healthy` | Strawberry | Healthy Foliage | True | True | UC IPM Strawberry Pest Management Guidelines |
| 28 | `Tomato___Bacterial_spot` | Tomato | Bacterial Spot (*Xanthomonas*) | False | True | Univ of Florida IFAS Extension / USDA ARS |
| 29 | `Tomato___Early_blight` | Tomato | Early Blight (*Alternaria linariae*) | False | True | Penn State Extension / Cornell Vegetable MD |
| 30 | `Tomato___Late_blight` | Tomato | Late Blight (*Phytophthora infestans*) | False | True | Cornell Vegetable MD Online / USDA |
| 31 | `Tomato___Leaf_Mold` | Tomato | Leaf Mold (*Passalora fulva*) | False | True | Univ of Minnesota Extension / Cornell |
| 32 | `Tomato___Septoria_leaf_spot` | Tomato | Septoria Leaf Spot (*Septoria lycopersici*) | False | True | Missouri Botanical Garden / Purdue Extension |
| 33 | `Tomato___Spider_mites Two-spotted_spider_mite` | Tomato | Two-Spotted Spider Mite (*Tetranychus urticae*) | False | True | UC IPM Online / Univ of Florida IFAS |
| 34 | `Tomato___Target_Spot` | Tomato | Target Spot (*Corynespora cassiicola*) | False | True | Univ of Florida IFAS EDIS Publication |
| 35 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Tomato | Tomato Yellow Leaf Curl Virus (*TYLCV*) | False | True | Univ of Florida IFAS / USDA ARS |
| 36 | `Tomato___Tomato_mosaic_virus` | Tomato | Tomato Mosaic Virus (*ToMV*) | False | True | Univ of Massachusetts Amherst Extension / UC IPM |
| 37 | `Tomato___healthy` | Tomato | Healthy Foliage | True | True | Cornell Cooperative Extension Tomato IPM |

---

## 4. Coverage Summary Metrics (Dynamic Query)

The metrics below were calculated dynamically from `plant_disease.db` by [`scripts/generate_phase11_coverage.py`](file:///d:/codes/plant-disease-ai/scripts/generate_phase11_coverage.py) and [`scripts/verify_phase11_database.py`](file:///d:/codes/plant-disease-ai/scripts/verify_phase11_database.py):

- **Total Model Classes:** 38
- **Total Database Mappings:** 38 (100% of model classes represented)
- **Detailed Disease Profiles:** 26
- **Healthy Plant Classes:** 12
- **Detailed Information Available:** 38 (26 diseases + 12 healthy)
- **Information Unavailable Classes:** 0
- **Duplicate Class Mappings:** 0
- **Traceable Authoritative Sources:** 38 / 38 classes attributed

---

## 5. Traceability & Source Breakdown

All 26 disease profiles cite verified agricultural extension services, government agencies, and university plant pathology programs:
1. **Cornell University / Vegetable MD Online**: Apple Scab, Late Blight, Squash Powdery Mildew, Tomato Leaf Mold
2. **University of Florida IFAS Extension**: Citrus Greening, Pepper Bacterial Spot, Tomato Target Spot, Tomato Yellow Leaf Curl Virus, Two-Spotted Spider Mite
3. **Penn State Extension**: Apple Black Rot, Grape Leaf Blight, Stone Fruit Guidelines, Tomato Early Blight
4. **Purdue University Extension**: Cedar Apple Rust, Corn Common Rust, Septoria Leaf Spot, Commercial Vegetable Guide
5. **University of California Statewide IPM (UC IPM)**: Grape Esca, Strawberry Leaf Scorch, Cherry Powdery Mildew, Tomato Mosaic Virus
6. **Iowa State University Extension / Crop Protection Network**: Corn Gray Leaf Spot, Northern Corn Leaf Blight, Soybean Integrated Crop Guide
7. **Ohio State University Extension**: Grape Black Rot, Strawberry Pathology
8. **University of Wisconsin-Madison Extension / USDA ARS**: Potato Early Blight, Potato Late Blight
9. **North Carolina State Extension / Michigan State University**: Blueberry Management, Peach Bacterial Spot

---

## 6. API Endpoints

The disease catalog endpoints are exposed under `/api/v1/diseases`:

1. `GET /api/v1/diseases`
   - Returns paginated list of botanical profiles with full metadata.
2. `GET /api/v1/diseases/coverage`
   - Returns dynamic database coverage metrics across all 38 model classes.
3. `GET /api/v1/diseases/lookup/search`
   - Multi-parameter search by `plant`, `disease`, `class_name` (or `model_class`), or free-text query `q`.
   - Case-insensitive, whitespace-tolerant, deterministic.
4. `GET /api/v1/diseases/class/{model_class_name}`
   - Exact model token lookup with fallback handling.
5. `GET /api/v1/diseases/plant/{plant_name}`
   - Lists all diseases and healthy status entries for a specific host plant.
6. `GET /api/v1/diseases/{id}`
   - Integer primary key lookup.

### Prediction Pipeline Integration
When calling `POST /api/v1/predict`:
```
Model Inference (EfficientNetB0)
         ↓
Raw Class Token (e.g. "Tomato___Early_blight")
         ↓
DiseaseService.get_by_model_class(db, raw_class)
         ↓
PredictionResponseData:
{
  "predicted_class": "Tomato___Early_blight",
  "display_name": "Tomato Early Blight",
  "confidence": 0.9612,
  "information_available": true,
  "disease_information": {
    "plant_name": "Tomato",
    "disease_name": "Early Blight",
    "symptoms": "Dark brown to black necrotic spots with characteristic concentric rings...",
    "general_management": "Apply drip irrigation to minimize leaf wetness duration...",
    "prevention": "Rotate with non-solanaceous crops for a minimum of 2-3 years...",
    "source": "Penn State Extension / Cornell Vegetable MD"
  }
}
```
If a class lacks detailed information (`information_available: false`):
- `information_available` is `false`
- `disease_information` is `null`
- `message` provides: `"Detailed disease information is not currently available for this class."`

---

## 7. Seeding & Migration Safety

- **Deterministic & Idempotent**: [`backend/app/db/seed.py`](file:///d:/codes/plant-disease-ai/backend/app/db/seed.py) utilizes `model_class_name` as the stable key. Multiple seed executions modify 0 rows when current data matches seed data.
- **Non-destructive Migration**: [`backend/app/db/database.py`](file:///d:/codes/plant-disease-ai/backend/app/db/database.py) executes `_upgrade_sqlite_schema()`, inspecting `PRAGMA table_info(disease_information)` and issuing `ALTER TABLE ADD COLUMN` only for missing columns. Existing prediction records and historical IDs are 100% preserved.

---

## 8. Verification & Test Suite

### Phase 11 Test Suite
File: [`backend/tests/test_disease_information.py`](file:///d:/codes/plant-disease-ai/backend/tests/test_disease_information.py)  
Total Phase 11 Tests: 14 / 14 passed.
1. `test_list_diseases` — Verified 38 records returned.
2. `test_get_disease_by_id` — ID-based retrieval verified.
3. `test_search_by_plant` — Plant query and plant endpoint verified.
4. `test_search_by_disease` — Disease pathology query verified.
5. `test_search_by_model_class` — Token query and class endpoint verified.
6. `test_case_insensitive_search` — Mixed-case inputs handled deterministically.
7. `test_healthy_class_handling` — Verified healthy plants marked `is_healthy: True` without pathology claims.
8. `test_unavailable_information_handling` — Verified safe fallback message when `information_available: False`.
9. `test_all_38_model_classes_mapped` — Verified all 38 classes mapped from `artifacts/class_names.json`.
10. `test_duplicate_prevention` — Verified unique constraint on `model_class_name`.
11. `test_idempotent_seeding` — Verified seeding is non-destructive (0 duplicates).
12. `test_prediction_to_disease_lookup` — End-to-end inference to disease information verified.
13. `test_invalid_disease_id` — Handled with 404 HTTP status.
14. `test_unknown_model_class` — Handled with 404 HTTP status.

### End-to-End Verification Script
File: [`scripts/verify_phase11_database.py`](file:///d:/codes/plant-disease-ai/scripts/verify_phase11_database.py)  
Result: 10 / 10 automated checks passed successfully.

### Overall System Test Baseline
- **ML Test Suite (`ml/tests`):** 58 / 58 PASSED
- **Backend Test Suite (`backend/tests`):** 28 / 28 PASSED (14 original Phase 10 + 14 new Phase 11)
- **Combined Test Count:** 86 / 86 PASSED (100% pass rate)

---

## 9. Limitations & Ethical Boundary

1. **Academic Decision-Support Tool**: All disease management instructions are intended for educational and preliminary diagnostic assistance. They do not substitute on-site physical agronomic inspection or laboratory PCR/culture diagnostics.
2. **PlantVillage Domain**: The 38 classes correspond directly to laboratory-collected leaf disks on plain backgrounds from PlantVillage. Real-field images with multi-disease co-infection or environmental nutrient deficiencies require external calibration.
3. **No Chemical Prescription**: Chemical active ingredients are referenced strictly by standard extension literature; specific brand names and unregulated dosage recommendations are excluded by design to prevent improper agricultural applications.
