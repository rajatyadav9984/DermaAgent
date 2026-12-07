"""
DermaAgent - Main Flask Web Application
Serves the multimodal skin screening web interface, REST API endpoints,
Grad-CAM overlays, RAG-backed explanations, follow-up refinement, and history persistence.
"""

import io
import sys
import time
import urllib.request
import uuid
import webbrowser
from pathlib import Path
from threading import Thread

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
ML_DIR = PROJECT_ROOT / "ml"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
GRADCAM_DIR = PROJECT_ROOT / "model" / "gradcam"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from agents.orchestrator import DermaOrchestrator
from database.mongodb import get_database

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_FILE_SIZE = 10 * 1024 * 1024
MIN_DIMENSION = 32
MAX_DIMENSION = 6000

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static"),
    static_url_path="/static",
)


def validate_image(file_storage, max_size=MAX_FILE_SIZE):
    """Validate uploaded image extension, size limits, dimensions, and PIL integrity."""
    if file_storage is None or not hasattr(file_storage, "filename"):
        return False, "No file provided in request.", ""

    filename = file_storage.filename or ""
    if not filename.strip():
        return False, "No file selected.", ""

    if "." not in filename:
        return False, "File is missing an extension.", ""

    extension = filename.rsplit(".", 1)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type (.{extension}). Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}", ""

    file_storage.seek(0, io.SEEK_END)
    file_size = file_storage.tell()
    file_storage.seek(0)

    if file_size == 0:
        return False, "Uploaded file is empty (0 bytes).", extension

    if file_size > max_size:
        max_mb = max_size / (1024 * 1024)
        return False, f"File size exceeds maximum limit of {max_mb:.0f} MB.", extension

    try:
        image_bytes = file_storage.read()
        file_storage.seek(0)

        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()

        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width < MIN_DIMENSION or height < MIN_DIMENSION:
                return False, f"Image dimensions too small ({width}x{height}). Minimum is {MIN_DIMENSION}x{MIN_DIMENSION}.", extension
            if width > MAX_DIMENSION or height > MAX_DIMENSION:
                return False, f"Image dimensions too large ({width}x{height}). Maximum is {MAX_DIMENSION}x{MAX_DIMENSION}.", extension
    except Exception as err:
        return False, f"Corrupted or invalid image file: {str(err)}", extension

    return True, None, extension


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return response


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/about", methods=["GET"])
def about():
    return render_template("about.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Return service status, available models, RAG document count, and DB status."""
    skin_model = PROJECT_ROOT / "model" / "skin_model.pth"
    ham_fallback = PROJECT_ROOT / "model" / "real_skin_disease_model.pth"
    isic_model = PROJECT_ROOT / "model" / "isic2019_skin_disease_model.pth"

    orchestrator = DermaOrchestrator.get_instance()
    db = get_database()

    return jsonify({
        "status": "healthy",
        "service": "DermaAgent API",
        "version": "2.0.0",
        "models": {
            "ham10000_baseline": "available" if (skin_model.exists() or ham_fallback.exists()) else "not_found",
            "isic2019_classifier": "available" if isic_model.exists() else "not_trained",
        },
        "rag_documents": orchestrator.rag_retriever.document_count(),
        "database": db.health_status(),
    }), 200


@app.route("/api/predict", methods=["POST"])
def handle_prediction():
    """Run multimodal screening, RAG retrieval, Grad-CAM, and persist screening record."""
    if "image" not in request.files:
        return jsonify({
            "status": "error",
            "error": "No image file provided in request.",
        }), 400

    file = request.files["image"]
    is_valid, error_msg, extension = validate_image(file)
    if not is_valid:
        return jsonify({
            "status": "error",
            "error": error_msg,
        }), 400

    unique_filename = f"skin_{uuid.uuid4().hex[:8]}.{extension}"
    saved_image_path = UPLOADS_DIR / unique_filename
    file.save(saved_image_path)

    symptoms = request.form.getlist("symptoms")
    duration = request.form.get("duration", "").strip()
    body_area = request.form.get("body_area", "").strip()
    description = request.form.get("description", "").strip()
    model_type = request.form.get("model_type", "auto")

    if not symptoms and request.is_json:
        data = request.get_json(silent=True) or {}
        symptoms = data.get("symptoms", [])

    try:
        orchestrator = DermaOrchestrator.get_instance()
        result = orchestrator.run_screening(
            image_path=saved_image_path,
            model_type=model_type,
            symptoms=symptoms,
            duration=duration,
            body_area=body_area,
            description=description,
            generate_heatmap=True,
        )

        host_url = request.host_url.rstrip("/")
        result["image_url"] = f"{host_url}/uploads/{unique_filename}"
        result["symptoms"] = result["symptom_analysis"]["normalized_symptoms"]

        gradcam_path = result["explainability"].get("gradcam_path")
        if gradcam_path and Path(gradcam_path).exists():
            gradcam_name = Path(gradcam_path).name
            result["explainability"]["gradcam_available"] = True
            result["explainability"]["gradcam_url"] = f"{host_url}/gradcam/{gradcam_name}"
        else:
            result["explainability"]["gradcam_available"] = False
            result["explainability"]["gradcam_url"] = None

        db = get_database()
        save_info = db.save_screening({
            "image_filename": unique_filename,
            "model_type": result["model_type"],
            "symptoms": result["symptoms"],
            "duration": result["symptom_analysis"]["duration"],
            "body_area": result["symptom_analysis"]["body_area"],
            "description": result["symptom_analysis"]["description"],
            "predicted_class": result["prediction"]["disease"],
            "confidence": result["prediction"]["confidence"],
            "uncertainty_level": result["reliability"]["uncertainty_level"],
            "priority_level": result["risk_assessment"]["priority_level"],
            "multimodal_alignment": result["prediction"]["multimodal_alignment"],
            "rag_sources": result["explainability"]["rag_sources"],
        })
        result["screening_id"] = save_info["screening_id"]
        result["storage_backend"] = save_info["storage_backend"]

        return jsonify({
            "status": "success",
            "data": result,
        }), 200

    except Exception as err:
        print(f"[ERROR] Prediction failed: {err}")
        return jsonify({
            "status": "error",
            "error": str(err),
        }), 500


@app.route("/api/followup", methods=["POST"])
def handle_followup():
    """Re-run screening fusion and explanation using follow-up answers for an existing session."""
    payload = request.get_json(silent=True) or {}
    screening_id = payload.get("screening_id")
    followup_answers = payload.get("followup_answers") or {}

    if not screening_id:
        return jsonify({"status": "error", "error": "Missing screening_id."}), 400

    db = get_database()
    record = db.get_screening_by_id(screening_id)
    if not record:
        return jsonify({"status": "error", "error": "Screening record not found."}), 404

    image_filename = record.get("image_filename")
    image_path = UPLOADS_DIR / image_filename if image_filename else None
    if not image_path or not image_path.exists():
        return jsonify({"status": "error", "error": "Original uploaded image no longer available."}), 404

    try:
        orchestrator = DermaOrchestrator.get_instance()
        result = orchestrator.run_screening(
            image_path=image_path,
            model_type=record.get("model_type", "auto"),
            symptoms=record.get("symptoms", []),
            duration=record.get("duration", ""),
            body_area=record.get("body_area", ""),
            description=record.get("description", ""),
            followup_answers=followup_answers,
            generate_heatmap=True,
        )

        host_url = request.host_url.rstrip("/")
        result["image_url"] = f"{host_url}/uploads/{image_filename}"
        result["symptoms"] = result["symptom_analysis"]["normalized_symptoms"]
        result["screening_id"] = screening_id

        gradcam_path = result["explainability"].get("gradcam_path")
        if gradcam_path and Path(gradcam_path).exists():
            gradcam_name = Path(gradcam_path).name
            result["explainability"]["gradcam_available"] = True
            result["explainability"]["gradcam_url"] = f"{host_url}/gradcam/{gradcam_name}"
        else:
            result["explainability"]["gradcam_available"] = False
            result["explainability"]["gradcam_url"] = None

        db.update_followup(
            screening_id=screening_id,
            followup_answers=followup_answers,
            updated_summary={
                "symptoms": result["symptoms"],
                "duration": result["symptom_analysis"]["duration"],
                "body_area": result["symptom_analysis"]["body_area"],
                "predicted_class": result["prediction"]["disease"],
                "confidence": result["prediction"]["confidence"],
                "uncertainty_level": result["reliability"]["uncertainty_level"],
                "priority_level": result["risk_assessment"]["priority_level"],
                "multimodal_alignment": result["prediction"]["multimodal_alignment"],
                "rag_sources": result["explainability"]["rag_sources"],
            },
        )

        return jsonify({
            "status": "success",
            "data": result,
        }), 200
    except Exception as err:
        return jsonify({"status": "error", "error": str(err)}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    """Return recent saved screening records."""
    limit = request.args.get("limit", default=20, type=int)
    db = get_database()
    records = db.get_recent_screenings(limit=limit)
    resp = jsonify({
        "status": "success",
        "records": records,
        "storage": db.health_status(),
    })
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp, 200


@app.route("/uploads/<filename>", methods=["GET"])
def serve_upload(filename):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/gradcam/<filename>", methods=["GET"])
def serve_gradcam(filename):
    return send_from_directory(GRADCAM_DIR, filename)


def wait_and_open_browser(port=5000):
    """Poll /api/health until Flask is ready, then open browser."""
    for _ in range(30):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(f"http://127.0.0.1:{port}/")
                    return
        except Exception:
            pass


if __name__ == "__main__":
    print("\n[INFO] Starting DermaAgent Server...")
    print("[INFO] Web App will open at http://127.0.0.1:5000/ once ready...\n")
    Thread(target=wait_and_open_browser, daemon=True).start()
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
