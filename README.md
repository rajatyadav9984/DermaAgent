# DermaAgent - Skin Lesion Screening System

DermaAgent is a skin lesion image classification prototype built with PyTorch, Flask, and a modular multi-agent clinical support pipeline. It provides deep learning inference (HAM10000 7-class and ISIC 2019 8-class ResNet18 models), predictive uncertainty estimation using Shannon entropy, Grad-CAM visual heatmaps, and a web dashboard.

---

## Project Architecture & Directory Structure

```
DermaAgent/
|-- app.py                                # Root entry point for web application
|-- run_dermaagent.bat                    # Windows one-click server launcher
|-- requirements.txt                      # Python dependencies
|-- README.md                             # Project documentation
|-- .env.example                          # Environment variables template
|-- .gitignore                            # Git exclusion rules
|
|-- agents/                               # Multi-agent clinical decision support layer
|   |-- __init__.py
|   |-- orchestrator.py                   # Central agent coordinator
|   |-- image_quality_agent.py            # Blurriness, lighting & quality validation
|   |-- prediction_agent.py               # Formats disease class & top-k confidence
|   |-- reliability_agent.py              # Evaluates entropy & reliability advisory
|   |-- explainability_agent.py           # Grad-CAM visual heatmap linking
|   |-- risk_assessment_agent.py          # Screening triage priority & urgency
|   |-- question_agent.py                 # Clinical follow-up question generator
|   `-- skin_analysis_agent.py            # High-level analysis wrapper
|
|-- backend/                              # Flask REST API
|   |-- __init__.py
|   |-- app.py                            # Flask server and browser launcher
|   |-- routes/
|   |   |-- __init__.py
|   |   |-- predict_route.py              # POST /api/predict
|   |   `-- health_route.py               # GET /api/health
|   |-- services/
|   |   |-- __init__.py
|   |   `-- prediction_service.py         # Cached model manager & inference engine
|   `-- utils/
|       |-- __init__.py
|       `-- image_validator.py            # Image integrity, size & format checks
|
|-- frontend/                             # Web User Interface
|   |-- index.html                        # Main single-page application
|   |-- style.css                         # Application styles
|   |-- script.js                         # Frontend logic, camera & API client
|   `-- pages/
|       `-- about.html                    # Architecture & research info
|
|-- ml/                                   # Machine Learning & Computer Vision
|   |-- dataset_loader.py                 # PyTorch ISIC 2019 Dataset loader
|   |-- preprocess.py                     # Training & inference image transforms
|   |-- train_isic2019.py                 # 8-class ResNet18 training pipeline
|   |-- evaluate_real.py                  # Evaluation script for HAM10000 ResNet18
|   |-- evaluate_isic2019.py              # Evaluation script for ISIC 2019 ResNet18
|   |-- predict.py                        # Standalone inference script
|   |-- gradcam.py                        # PyTorch Grad-CAM heatmap generator
|   `-- uncertainty.py                    # Shannon entropy & uncertainty scoring
|
|-- configs/                              # Configuration files
|   |-- dataset_config.yaml               # Paths, class taxonomy & split config
|   `-- model_config.yaml                 # Backbones, hyperparameters & thresholds
|
|-- data_raw/                             # Raw datasets (HAM10000 & ISIC 2019)
|-- dataset_real/                         # HAM10000 train/val/test splits
|-- model/                                # Saved checkpoints & Grad-CAM outputs
|-- results/                              # Evaluation metrics & confusion matrices
|
|-- tests/                                # Automated Pytest Suite
|   |-- test_app.py                       # API endpoint & upload validation tests
|   |-- test_prediction.py                # Prediction service & entropy tests
|   `-- test_dataset.py                   # Ground truth & split integrity tests
|
|-- scripts/                              # Dataset & training helper scripts
|   |-- check_dataset.py                  # Dataset validation & overlap checker
|   |-- prepare_isic2019.py               # Lesion grouping & split generator
|   |-- prepare_isic2019_3way.py          # 3-way leakage-free split generator
|   `-- run_training.ps1                  # PowerShell training launcher
|
|-- uploads/                              # Temporary uploaded images
`-- logs/                                 # Execution logs
```

---

## Disease Taxonomy: HAM10000 vs ISIC 2019

| Class Code | Condition Name | Category | HAM10000 (7 Classes) | ISIC 2019 (8 Classes) |
|:---|:---|:---|:---:|:---:|
| **MEL** / `mel` | Melanoma | Malignant | Yes | Yes |
| **NV** / `nv` | Melanocytic Nevi (Moles) | Benign | Yes | Yes |
| **BCC** / `bcc` | Basal Cell Carcinoma | Malignant | Yes | Yes |
| **AK** / `akiec` | Actinic Keratosis / Bowen's | Pre-cancerous | Yes | Yes |
| **BKL** / `bkl` | Benign Keratosis | Benign | Yes | Yes |
| **DF** / `df` | Dermatofibroma | Benign | Yes | Yes |
| **VASC** / `vasc` | Vascular Lesion | Benign | Yes | Yes |
| **SCC** | Squamous Cell Carcinoma | Malignant | No | Yes |

Note: The baseline checkpoint `model/real_skin_disease_model.pth` is kept separate from the ISIC 2019 8-class checkpoint `model/isic2019_skin_disease_model.pth`.

---

## Quick Start (Windows PowerShell)

### 1. Activate Virtual Environment
```powershell
cd C:\DermaAgent
.\.venv\Scripts\Activate.ps1
```

### 2. Run Automated Tests
```powershell
pytest -v tests
```

### 3. Launch the Web Application
Run either:
```powershell
python app.py
```
or double-click / run the batch launcher:
```powershell
.\run_dermaagent.bat
```
The server starts on `http://127.0.0.1:5000/` and opens your default browser automatically.

---

## Dataset Preparation, Training & Evaluation

### 1. Leakage-Aware 3-Way Split (Train / Val / Test)
Partitions the 25,331 ISIC 2019 images into zero-leakage splits grouped by `lesion_id`:
- Train Split: 20,258 images (`data_raw/ISIC2019/isic2019_train_split.csv`)
- Validation Split: 2,500 images (`data_raw/ISIC2019/isic2019_val_split.csv`)
- Test Split: 2,573 images (`data_raw/ISIC2019/isic2019_test_split.csv`)

To regenerate the 3-way split:
```powershell
python scripts\prepare_isic2019_3way.py
```

### 2. ISIC 2019 8-Class Model Training
```powershell
python ml\train_isic2019.py --epochs 10 --batch-size 32 --lr 0.0001
```
For a fast smoke test:
```powershell
python ml\train_isic2019.py --smoke-test --epochs 2 --batch-size 16
```

### 3. Independent Test Set Evaluation
```powershell
python ml\evaluate_isic2019.py
```
Outputs are saved under `results/` (`isic2019_test_evaluation_report.md`, confusion matrix image, and JSON metrics).

---

## Medical Disclaimer

DermaAgent is an educational and research prototype. It does not provide medical diagnoses or clinical evaluations and is not a substitute for a qualified dermatologist or licensed physician.
