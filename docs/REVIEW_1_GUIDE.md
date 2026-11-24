# Project Review 1 Guide
## Major / Final-Year BTech AI & Data Science Project

---

## 1. Project Title
**Plant Disease Detection and Explainable Diagnosis Using Deep Learning**

---

## 2. Team Details
* **Student Name(s)**: [Student 1 Name / Roll No.], [Student 2 Name / Roll No.]
* **Degree**: Bachelor of Technology (BTech) in Artificial Intelligence & Data Science
* **Faculty Supervisor / Guide**: [Supervisor Name & Designation]
* **Academic Year**: 2025–2026

---

## 3. Introduction
Agriculture serves as the foundation of food security and rural livelihoods. Early and accurate detection of foliar crop diseases is critical to preventing catastrophic yield losses. While deep convolutional neural networks (CNNs) have shown remarkable image classification accuracy, traditional "black-box" models lack interpretability. Farmers and agricultural extension officers need transparent, trustworthy insights explaining *why* an AI model made a particular diagnosis. This project combines state-of-the-art EfficientNetB0 transfer learning with Gradient-weighted Class Activation Mapping (Grad-CAM) to provide both disease classification and visual spatial verification of lesion hotspots.

---

## 4. Problem Statement
Manual inspection of crop leaves by human agronomists is labor-intensive, slow, and inaccessible to millions of smallholder farmers in remote regions. Existing automated systems often suffer from:
1. Lack of explainability, leading to low user trust.
2. Inability to distinguish leaf lesions from background soil or illumination artifacts.
3. Brittle architectures that fail to generalize from laboratory datasets to real agricultural field conditions.
4. Absence of integrated crop management advice connected directly to diagnostic outputs.

---

## 5. Objectives
1. Implement a multiclass deep learning classification model using EfficientNetB0 with two-stage transfer learning.
2. Formulate dynamic class discovery from folder structures to support flexible crop varieties without hardcoded class limits.
3. Integrate Grad-CAM explainable AI to produce visual saliency heatmaps highlighting leaf regions driving classifications.
4. Establish an empirical baseline using a custom Simple CNN to scientifically quantify transfer learning performance gains.
5. Build an asynchronous, production-style FastAPI backend with image validation, rate limiting, and relational database persistence.
6. Design an agricultural-themed React web application enabling leaf upload, confidence estimation, interactive Grad-CAM inspection, and historical archive management.

---

## 6. Literature Survey

The following placeholder table outlines the literature survey framework. Verified peer-reviewed papers will be populated by the project team from IEEE, Springer, and Elsevier indexing databases.

| Paper No. | Title | Authors | Year | Methodology Used | Limitation | Source/DOI |
|---|---|---|---|---|---|---|
| 1 | [Paper Title Placeholder 1] | [Authors Placeholder] | [Year] | [Methodology Used] | [Limitation] | [Source/DOI] |
| 2 | [Paper Title Placeholder 2] | [Authors Placeholder] | [Year] | [Methodology Used] | [Limitation] | [Source/DOI] |
| 3 | [Paper Title Placeholder 3] | [Authors Placeholder] | [Year] | [Methodology Used] | [Limitation] | [Source/DOI] |
| 4 | [Paper Title Placeholder 4] | [Authors Placeholder] | [Year] | [Methodology Used] | [Limitation] | [Source/DOI] |
| 5 | [Paper Title Placeholder 5] | [Authors Placeholder] | [Year] | [Methodology Used] | [Limitation] | [Source/DOI] |

---

## 7. Research Gap
* **Explainability Deficit**: High accuracy figures in prior studies rarely verify whether the network is learning true pathological features or background artifacts.
* **Controlled-to-Field Transfer**: Existing benchmarks perform poorly when deployed on real-world crops with variable illumination and leaf orientations.
* **Diagnostic & Action Gap**: Most research terminates at generating a softmax probability, without linking predictions to actionable, non-prescriptive management practices.

---

## 8. Proposed System
The proposed platform follows a modern three-tier decoupled architecture:
* **Deep Learning Layer**: EfficientNetB0 backbone + Global Average Pooling + Dropout + Softmax head.
* **Explainability Layer**: Grad-CAM gradient calculation targeting the `top_conv` convolutional layer.
* **Backend Layer**: FastAPI v1 REST API with SQLite/SQLAlchemy ORM.
* **Client Layer**: React 18 single-page application with modern responsive CSS tokens and interactive Grad-CAM viewers.

---

## 9. Dataset
* **Primary Dataset**: PlantVillage (Open access repository of healthy and diseased plant leaves).
* **Secondary Evaluation Dataset**: PlantDoc (External real-world field photographs).
* **Target Crops**: Tomato, Potato, Bell Pepper, Apple, Corn, Grape, Peach, Strawberry.
* **Partitioning**: 70% Training, 15% Validation, 15% Test.

---

## 10. Work Plan
1. **Phase 1**: Project setup, architecture scaffolding, backend and frontend foundations *(Completed)*.
2. **Phase 2–4**: Dataset acquisition, preprocessing, data augmentation, and exploratory data analysis.
3. **Phase 5–7**: Baseline CNN implementation, EfficientNetB0 transfer learning, and evaluation metrics generation.
4. **Phase 8–9**: Grad-CAM explainability implementation and PlantDoc external generalization study.
5. **Phase 10–13**: Full FastAPI integration, database persistence, React UI features, and dashboard analytics.
6. **Phase 14–16**: Automated testing, containerization, deployment, and final academic report.

---

## 11. IEEE References
1. [Reference Placeholder 1: Full citation to be added according to IEEE format]
2. [Reference Placeholder 2: Full citation to be added according to IEEE format]
3. [Reference Placeholder 3: Full citation to be added according to IEEE format]
4. [Reference Placeholder 4: Full citation to be added according to IEEE format]
5. [Reference Placeholder 5: Full citation to be added according to IEEE format]
