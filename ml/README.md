# Machine Learning Architecture & Modules

This directory contains deep learning pipelines, data augmentation definitions, model training scripts, and Jupyter notebooks.

## Directory Layout
* **`data/`**: Subdivided into `raw/`, `processed/`, and `splits/`.
* **`notebooks/`**:
  * `01_dataset_analysis.ipynb`: Exploratory Data Analysis & class distributions.
  * `02_preprocessing.ipynb`: Image resizing and realistic augmentation verification.
  * `03_model_training.ipynb`: Colab-compatible 18-step training workflow.
  * `04_model_evaluation.ipynb`: Generalization analysis and confusion matrix calculation.
* **`src/`**:
  * `config.py`: Central hyperparameters (image size, batch size, learning rates, epochs).
  * `dataset.py`: Dynamic class discovery and `tf.data` dataset generation.
  * `augmentation.py`: Realistic botanical augmentations (flips, rotations, zoom, contrast).
  * `preprocessing.py`: RGB normalization and image resizing.
  * `model.py`: Simple CNN baseline and EfficientNetB0 transfer learning architecture.
  * `train.py`: Two-stage training workflow (frozen backbone + top-layer fine-tuning).
  * `evaluate.py`: Test set evaluation and metrics generation.
  * `gradcam.py`: Dynamic conv layer Grad-CAM saliency computation.
  * `predict.py`: Standalone CLI inference helper.
* **`models/`**: Destination for training checkpoints.
* **`reports/`**: Destination for evaluation reports and plots.

> **Phase 1 Status**: ML source code, architecture templates, and notebooks are scaffolded. Model training and evaluation will be executed in Phase 5–8 upon dataset ingestion.
