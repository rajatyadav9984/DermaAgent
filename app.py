"""
DermaAgent - Main Flask Web Application
Serves the multimodal skin screening web interface, REST API endpoints,
Grad-CAM overlays, FAISS RAG explanations, follow-up refinement, and history persistence.
"""

import io
import os
import re
import secrets
import sys
import time
import urllib.request
import uuid
import webbrowser
from pathlib import Path
from threading import Thread

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from PIL import Image
from werkzeug.utils import secure_filename

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
ML_DIR = PROJECT_ROOT / "ml"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
GRADCAM_DIR = PROJECT_ROOT / "model" / "gradcam"

load_dotenv(PROJECT_ROOT / ".env")

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from agents.orchestrator import DermaOrchestrator
from database.mongodb import get_database

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "10"))
MAX_FILE_SIZE = MAX_UPLOAD_MB * 1024 * 1024
MIN_DIMENSION = 32
MAX_DIMENSION = 6000
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static"),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "").strip() or secrets.token_urlsafe(32)


def _get_media_serializer():
    return URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="dermaagent-media")


def _sign_media_token(kind, filename):
    return _get_media_serializer().dumps({"kind": kind, "filename": filename})


def _verify_media_token(token, kind, filename, max_age=3600):
    if not token:
        return False
    try:
        data = _get_media_serializer().loads(token, max_age=max_age)
        return data.get("kind") == kind and data.get("filename") == filename
    except (BadSignature, SignatureExpired):
        return False


def validate_image(file_storage, max_size=MAX_FILE_SIZE):
    """Validate uploaded image extension, size limits, dimensions, and PIL integrity."""
    if file_storage is None or not hasattr(file_storage, "filename"):
        return False, "No file provided in request.", ""

    raw_name = secure_filename(file_storage.filename or "")
    if not raw_name.strip():
        return False, "No file selected.", ""

    if "." not in raw_name:
        return False, "File is missing an extension.", ""

    extension = raw_name.rsplit(".", 1)[1].lower()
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


@app.errorhandler(413)
def handle_file_too_large(_err):
    return jsonify({
        "status": "error",
        "error": f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
    }), 413


@app.after_request
def add_security_and_cors_headers(response):
    allowed_origin = os.environ.get("ALLOWED_ORIGIN", "http://127.0.0.1:5000")
    req_origin = request.headers.get("Origin")
    if req_origin and (req_origin == allowed_origin or req_origin.startswith("http://localhost:") or req_origin.startswith("http://127.0.0.1:")):
        response.headers["Access-Control-Allow-Origin"] = req_origin
        response.headers["Vary"] = "Origin"
    else:
        response.headers["Access-Control-Allow-Origin"] = allowed_origin

    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "same-origin"

    if request.path.startswith("/api/") or request.path.startswith("/uploads/") or request.path.startswith("/gradcam/"):
        response.headers["Cache-Control"] = "private, no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/about", methods=["GET"])
def about():
    return render_template("about.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Return service status, HAM10000 model, expandable registry, RAG FAISS index, and DB status."""
    skin_model = PROJECT_ROOT / "model" / "skin_model.pth"
    ham_fallback = PROJECT_ROOT / "model" / "real_skin_disease_model.pth"

    orchestrator = DermaOrchestrator.get_instance()
    db = get_database()

    return jsonify({
        "status": "healthy",
        "service": "DermaAgent API",
        "version": "2.0.0",
        "models": {
            "ham10000_resnet18": "available" if (skin_model.exists() or ham_fallback.exists()) else "not_found",
        },
        "registry": orchestrator.disease_screening_agent.get_registry_summary(),
        "rag_documents": orchestrator.rag_retriever.document_count(),
        "rag_backend": orchestrator.rag_retriever.vector_backend,
        "rag_embedding_dim": orchestrator.rag_retriever.embedding_dim,
        "database": db.health_status(),
    }), 200


@app.route("/api/predict", methods=["POST"])
def handle_prediction():
    """Run multimodal screening, image quality gating, RAG retrieval, Grad-CAM, and DB save."""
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
    default_model = os.environ.get("DEFAULT_MODEL", "ham10000")
    model_type = request.form.get("model_type", default_model)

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
        upload_token = _sign_media_token("upload", unique_filename)
        result["image_url"] = f"{host_url}/uploads/{unique_filename}?token={upload_token}"
        result["symptoms"] = result["symptom_analysis"]["normalized_symptoms"]

        if result.get("reupload_required"):
            result["explainability"]["gradcam_available"] = False
            result["explainability"]["gradcam_url"] = None
            return jsonify({
                "status": "success",
                "data": result,
            }), 200

        gradcam_path = result["explainability"].get("gradcam_path")
        if gradcam_path and Path(gradcam_path).exists():
            gradcam_name = Path(gradcam_path).name
            gradcam_token = _sign_media_token("gradcam", gradcam_name)
            result["explainability"]["gradcam_available"] = True
            result["explainability"]["gradcam_url"] = f"{host_url}/gradcam/{gradcam_name}?token={gradcam_token}"
        else:
            result["explainability"]["gradcam_available"] = False
            result["explainability"]["gradcam_url"] = None

        db = get_database()
        save_info = db.save_screening({
            "user_id": f"anon_{uuid.uuid4().hex[:8]}",
            "image_reference": unique_filename,
            "image_filename": unique_filename,
            "model_version": result["model_type"],
            "model_type": result["model_type"],
            "symptoms": result["symptoms"],
            "duration": result["symptom_analysis"]["duration"],
            "body_area": result["symptom_analysis"]["body_area"],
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
            "error": "An internal error occurred while analyzing the image.",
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
    if not image_filename or not SAFE_FILENAME_RE.match(image_filename):
        return jsonify({"status": "error", "error": "Invalid image reference."}), 400

    image_path = UPLOADS_DIR / image_filename
    if not image_path.exists():
        return jsonify({"status": "error", "error": "Original uploaded image no longer available."}), 404

    try:
        orchestrator = DermaOrchestrator.get_instance()
        result = orchestrator.run_screening(
            image_path=image_path,
            model_type=record.get("model_type", "ham10000"),
            symptoms=record.get("symptoms", []),
            duration=record.get("duration", ""),
            body_area=record.get("body_area", ""),
            description=record.get("description", ""),
            followup_answers=followup_answers,
            generate_heatmap=True,
        )

        host_url = request.host_url.rstrip("/")
        upload_token = _sign_media_token("upload", image_filename)
        result["image_url"] = f"{host_url}/uploads/{image_filename}?token={upload_token}"
        result["symptoms"] = result["symptom_analysis"]["normalized_symptoms"]
        result["screening_id"] = screening_id

        gradcam_path = result["explainability"].get("gradcam_path")
        if gradcam_path and Path(gradcam_path).exists():
            gradcam_name = Path(gradcam_path).name
            gradcam_token = _sign_media_token("gradcam", gradcam_name)
            result["explainability"]["gradcam_available"] = True
            result["explainability"]["gradcam_url"] = f"{host_url}/gradcam/{gradcam_name}?token={gradcam_token}"
        else:
            result["explainability"]["gradcam_available"] = False
            result["explainability"]["gradcam_url"] = None

        if result.get("prediction"):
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
        print(f"[ERROR] Follow-up failed: {err}")
        return jsonify({"status": "error", "error": "Could not update screening with follow-up answers."}), 500


@app.route("/api/ask", methods=["POST"])
def handle_rag_question():
    """Answer additional user questions about the predicted skin condition via RAG."""
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    screening_id = payload.get("screening_id")
    disease = str(payload.get("disease", "")).strip() or None

    if not question:
        return jsonify({"status": "error", "error": "Please enter a question to ask."}), 400
    if len(question) > 400:
        return jsonify({"status": "error", "error": "Question is too long (maximum 400 characters)."}), 400

    symptom_context = {}
    if screening_id:
        record = get_database().get_screening_by_id(screening_id)
        if record:
            disease = disease or record.get("predicted_class")
            symptom_context = {"normalized_symptoms": record.get("symptoms", [])}

    try:
        orchestrator = DermaOrchestrator.get_instance()
        qa_result = orchestrator.answer_question(
            question=question,
            disease=disease,
            symptom_context=symptom_context,
        )
        return jsonify({
            "status": "success",
            "data": qa_result,
        }), 200
    except Exception as err:
        print(f"[ERROR] RAG Q&A failed: {err}")
        return jsonify({"status": "error", "error": "Could not generate an answer right now."}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    """Return recent saved screening records."""
    limit = request.args.get("limit", default=20, type=int)
    db = get_database()
    records = db.get_recent_screenings(limit=limit)
    return jsonify({
        "status": "success",
        "records": records,
        "storage": db.health_status(),
    }), 200


@app.route("/uploads/<filename>", methods=["GET"])
def serve_upload(filename):
    if not SAFE_FILENAME_RE.match(filename) or ".." in filename:
        return jsonify({"status": "error", "error": "Invalid filename."}), 400
    token = request.args.get("token", "")
    if not _verify_media_token(token, "upload", filename):
        return jsonify({"status": "error", "error": "Unauthorized access to uploaded image."}), 403
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/gradcam/<filename>", methods=["GET"])
def serve_gradcam(filename):
    if not SAFE_FILENAME_RE.match(filename) or ".." in filename:
        return jsonify({"status": "error", "error": "Invalid filename."}), 400
    token = request.args.get("token", "")
    if not _verify_media_token(token, "gradcam", filename):
        return jsonify({"status": "error", "error": "Unauthorized access to Grad-CAM image."}), 403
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
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("DEBUG", "False").strip().lower() == "true"

    print("\n[INFO] Starting DermaAgent Server...")
    print(f"[INFO] Web App will open at http://{host}:{port}/ once ready...\n")
    Thread(target=wait_and_open_browser, args=(port,), daemon=True).start()
    app.run(host=host, port=port, debug=debug)
