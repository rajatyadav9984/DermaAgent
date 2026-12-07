# DermaAgent - Uncertainty-Aware Multimodal Agentic Skin Screening

DermaAgent is an uncertainty-aware multimodal agentic framework for preliminary skin disease screening. It combines deep learning skin lesion classification (HAM10000 7-class and ISIC 2019 8-class ResNet18 models), structured symptom and context processing, multimodal fusion, Shannon entropy and margin-based uncertainty assessment, Retrieval-Augmented Generation (RAG) from a curated dermatology knowledge base, Grad-CAM visual heatmaps, and screening history persistence.

---

## Project Architecture & Directory Structure

```
DermaAgent/
|-- app.py                                # Flask web application & REST API entry point
|-- run_dermaagent.bat                    # Windows one-click server launcher
|-- requirements.txt                      # Python dependencies
|-- README.md                             # Project documentation
|-- .env.example                          # Environment variables template
|-- .gitignore                            # Git exclusion rules
|
|-- agents/                               # Multi-agent screening pipeline
|   |-- __init__.py
|   |-- orchestrator.py                   # Central shared-state orchestrator
|   |-- image_quality_agent.py            # Blur, brightness, contrast & resolution checks
|   |-- disease_screening_agent.py        # ResNet18 inference & multimodal fusion
|   |-- symptom_agent.py                  # Synonym normalization, duration, body area & text parsing
|   |-- uncertainty_agent.py              # Shannon entropy & top-2 margin ambiguity check
|   |-- question_agent.py                 # Adaptive follow-up question generator
|   |-- risk_agent.py                     # Screening priority assessment (Low / Moderate / High)
|   `-- explanation_agent.py              # Synthesizes prediction, RAG passages & Grad-CAM summary
|
|-- model/                                # Trained model checkpoints & Grad-CAM outputs
|   |-- skin_model.pth                    # Default 7-class HAM10000 ResNet18 checkpoint
|   |-- real_skin_disease_model.pth       # Baseline 7-class checkpoint
|   |-- isic2019_skin_disease_model.pth   # 8-class ISIC 2019 ResNet18 checkpoint
|   `-- gradcam/                          # Generated Grad-CAM heatmap overlays
|
|-- rag/                                  # Retrieval-Augmented Generation layer
|   |-- __init__.py
|   |-- retriever.py                      # TF-IDF vector index & cosine-similarity retriever
|   `-- documents/                        # Curated dermatology screening reference documents
|
|-- database/                             # Persistence layer
|   |-- __init__.py
|   `-- mongodb.py                        # MongoDB screening history store (with JSON fallback)
|
|-- templates/                            # Flask Jinja2 HTML templates
|   |-- index.html                        # Main screening & follow-up interface
|   `-- about.html                        # Architecture & disclaimer page
|
|-- static/                               # Frontend static assets
|   |-- style.css                         # Application styles
|   `-- script.js                         # Camera, upload, API calls, RAG & history client
|
|-- uploads/                              # Uploaded skin images
|-- ml/                                   # Training, evaluation, Grad-CAM & uncertainty utilities
|-- configs/                              # YAML configurations
|-- scripts/                              # Dataset validation & split scripts
`-- tests/                                # Automated Pytest suite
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
or double-click / run:
```powershell
.\run_dermaagent.bat
```
The server starts on `http://127.0.0.1:5000/` and opens your default browser automatically.

---

## Medical Disclaimer

DermaAgent is an educational and research prototype. It does not provide medical diagnoses or clinical evaluations and is not a substitute for a qualified dermatologist or licensed physician.
