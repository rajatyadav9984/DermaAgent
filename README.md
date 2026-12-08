# DermaAgent - Uncertainty-Aware Multimodal Agentic Skin Screening

DermaAgent is an uncertainty-aware multimodal agentic framework for preliminary skin disease screening on the 7-class HAM10000 dataset. It combines ResNet18 skin lesion classification with 4-view Test-Time Augmentation (TTA), structured symptom and context processing, multimodal fusion, Shannon entropy and margin-based uncertainty estimation, FAISS-backed Retrieval-Augmented Generation (RAG), Grad-CAM visual heatmaps, and screening history persistence.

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
|   |-- disease_screening_agent.py        # Registry-driven HAM10000 ResNet18 + TTA + fusion
|   |-- symptom_agent.py                  # Synonym normalization, duration, body area & text parsing
|   |-- uncertainty_agent.py              # Shannon entropy & top-2 margin ambiguity check
|   |-- question_agent.py                 # Adaptive follow-up question generator
|   |-- risk_agent.py                     # Screening priority assessment (Low / Moderate / High)
|   `-- explanation_agent.py              # Synthesizes prediction, RAG passages & Grad-CAM summary
|
|-- model/                                # Trained model checkpoints & Grad-CAM outputs
|   |-- skin_model.pth                    # Active HAM10000 7-class ResNet18 checkpoint
|   |-- real_skin_disease_model.pth       # Preserved baseline 7-class checkpoint
|   `-- gradcam/                          # Generated Grad-CAM heatmap overlays
|
|-- rag/                                  # Retrieval-Augmented Generation layer
|   |-- __init__.py
|   |-- retriever.py                      # FAISS IndexFlatIP + dense embedding retriever
|   `-- documents/                        # Curated HAM10000 dermatology reference documents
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
|-- configs/                              # Registry & YAML configurations
|   |-- registry.json                     # Expandable disease & model registry
|   |-- dataset_config.yaml               # HAM10000 dataset configuration
|   `-- model_config.yaml                 # Model & inference configuration
|
|-- uploads/                              # Token-protected uploaded skin images
|-- ml/                                   # Training, evaluation, Grad-CAM & uncertainty utilities
`-- tests/                                # Automated Pytest suite
```

---

## HAM10000 Disease Taxonomy (7 Classes)

| Class Code | Condition Name | Category |
|:---|:---|:---|
| `akiec` | Actinic Keratosis / Bowen's Disease | Pre-cancerous |
| `bcc` | Basal Cell Carcinoma | Malignant |
| `bkl` | Benign Keratosis | Benign |
| `df` | Dermatofibroma | Benign |
| `mel` | Melanoma | Malignant |
| `nv` | Melanocytic Nevi (Moles) | Benign |
| `vasc` | Vascular Lesion | Benign |

---

## Quick Start (Windows PowerShell)

### 1. Activate Virtual Environment
```powershell
cd C:\DermaAgent
.\.venv\Scripts\Activate.ps1
```

### 2. Optional Environment Configuration
Copy `.env.example` to `.env` to configure `SECRET_KEY`, `MONGODB_URI`, or an optional LLM provider (`LLM_PROVIDER=openai|gemini`, `LLM_API_KEY=...`). Without an external API key, `ExplanationAgent` runs in local grounded extractive mode using FAISS-retrieved passages.

### 3. Run Automated Tests
```powershell
pytest -v tests
```

### 4. Evaluated HAM10000 Model Metrics (`dataset_real/test`, 1,481 images)
- Accuracy: `83.93%` (up from `77.65%` baseline)
- Weighted Precision: `83.78%`
- Weighted Recall: `83.93%`
- Weighted F1-score: `83.67%`
- Macro F1-score: `70.41%` (up from `64.09%` baseline)

### 5. Launch the Web Application
Run either:
```powershell
python app.py
```
or:
```powershell
.\run_dermaagent.bat
```
The server starts on `http://127.0.0.1:5000/` and opens your default browser automatically.

---

## Medical Disclaimer

Derma Agent is an educational and preliminary skin screening prototype. It does not provide medical diagnoses and is not a substitute for professional medical advice.
