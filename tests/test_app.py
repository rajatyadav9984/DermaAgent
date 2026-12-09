"""
DermaAgent - Web API Integration Tests
Tests /, /about, /api/health, /api/predict, /api/followup, /api/history,
validation, RAG retrieval, and multi-agent payloads.
"""

import io
from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module
from app import app
from database.mongodb import ScreeningDatabase


@pytest.fixture
def client(tmp_path, monkeypatch):
    test_db = ScreeningDatabase(
        mongo_uri="mongodb://127.0.0.1:29999/",
        fallback_path=tmp_path / "test_history.json",
    )
    test_uploads = tmp_path / "uploads"
    test_uploads.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("app.get_database", lambda: test_db)
    monkeypatch.setattr(app_module, "UPLOADS_DIR", test_uploads)
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_pages_and_static_assets(client):
    """GET / and /about and static assets return 200."""
    assert client.get("/").status_code == 200
    assert client.get("/about").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/script.js").status_code == 200


def test_health_endpoint(client):
    """GET /api/health returns healthy status, HAM10000 model, registry, FAISS RAG info, and DB status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "SAMEORIGIN"
    data = response.get_json()
    assert data["status"] == "healthy"
    assert data["models"]["ham10000_resnet18"] == "available"
    assert len(data["registry"]["supported_diseases"]) == 7
    assert data["rag_documents"] >= 8
    assert data["rag_backend"] == "faiss"
    assert data["rag_embedding_dim"] > 0
    assert "database" in data


def test_predict_poor_quality_image_gating(client):
    """POST /api/predict with very dark, low-contrast image triggers re-upload instead of forcing a prediction."""
    from PIL import Image
    dark_img = Image.new("RGB", (224, 224), color=(5, 5, 5))
    buf = io.BytesIO()
    dark_img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/api/predict",
        data={"image": (buf, "too_dark.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()["data"]
    assert payload["reupload_required"] is True
    assert payload["prediction"] is None
    assert payload["image_quality"]["is_acceptable"] is False
    assert payload["explainability"]["gradcam_available"] is False


def test_upload_route_rejects_unsafe_and_unauthorized_access(client):
    """GET /uploads/ rejects unsafe filenames (400) and unauthenticated requests (403)."""
    resp_bad = client.get("/uploads/bad$name.jpg")
    assert resp_bad.status_code == 400

    resp_unauth = client.get("/uploads/skin_12345678.jpg")
    assert resp_unauth.status_code == 403

    resp_gradcam_unauth = client.get("/gradcam/gradcam_akiec_test.jpg")
    assert resp_gradcam_unauth.status_code == 403


def test_predict_no_image(client):
    """POST /api/predict without an image file returns 400 Bad Request."""
    response = client.post("/api/predict", data={})
    assert response.status_code == 400
    data = response.get_json()
    assert data["status"] == "error"
    assert "No image file provided" in data["error"]


def test_predict_invalid_extension(client):
    """POST /api/predict with unsupported extension returns 400."""
    data = {"image": (io.BytesIO(b"dummy text content"), "test_file.txt")}
    response = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    res = response.get_json()
    assert res["status"] == "error"
    assert "Unsupported file type" in res["error"]


def test_predict_corrupted_image(client):
    """POST /api/predict with corrupt jpg bytes returns 400."""
    data = {"image": (io.BytesIO(b"\xFF\xD8\xFFcorrupted_invalid_data"), "corrupt.jpg")}
    response = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    res = response.get_json()
    assert res["status"] == "error"
    assert "Corrupted or invalid image" in res["error"]


def test_predict_valid_image_and_followup_and_history(client):
    """POST /api/predict returns full multimodal + RAG payload, supports /api/followup and /api/history."""
    test_img = PROJECT_ROOT / "dataset_real" / "test" / "akiec" / "ISIC_0024511.jpg"
    if not test_img.exists():
        pytest.skip("Test image not available in dataset_real/test.")

    with open(test_img, "rb") as f:
        data = {
            "image": (f, "ISIC_0024511.jpg"),
            "symptoms": ["irritation", "redness"],
            "duration": "1 - 6 months",
            "body_area": "Face / Scalp",
            "description": "Rough scaly patch on cheek",
        }
        response = client.post("/api/predict", data=data, content_type="multipart/form-data")

    assert response.status_code == 200
    res = response.get_json()
    assert res["status"] == "success"
    payload = res["data"]

    assert "screening_id" in payload
    assert "prediction" in payload
    assert 0 <= payload["prediction"]["confidence"] <= 100
    assert len(payload["prediction"]["top3"]) == 3
    assert "itching" in payload["symptom_analysis"]["normalized_symptoms"]
    assert "scaling" in payload["symptom_analysis"]["normalized_symptoms"]

    assert "reliability" in payload
    assert payload["reliability"]["uncertainty_level"] in ["Low", "Moderate", "High"]
    assert "top2_margin" in payload["reliability"]

    assert "rag_knowledge" in payload
    assert len(payload["rag_knowledge"]) > 0
    assert "summary" in payload["explainability"]
    assert "gradcam_available" in payload["explainability"]
    if payload["explainability"]["gradcam_url"]:
        gradcam_rel = "/" + payload["explainability"]["gradcam_url"].split("/", 3)[3]
        assert client.get(gradcam_rel).status_code == 200
        assert client.get(gradcam_rel.split("?")[0]).status_code == 403

    # Test /api/followup refinement
    followup_resp = client.post(
        "/api/followup",
        json={
            "screening_id": payload["screening_id"],
            "followup_answers": {"evolution": "yes", "notes": "bleeding when rubbed"},
        },
    )
    assert followup_resp.status_code == 200
    f_data = followup_resp.get_json()["data"]
    assert "bleeding" in f_data["symptom_analysis"]["normalized_symptoms"]

    # Test /api/ask RAG Q&A (empty fails with 400; valid question returns grounded answer)
    bad_qa = client.post("/api/ask", json={"question": "   "})
    assert bad_qa.status_code == 400

    qa_resp = client.post(
        "/api/ask",
        json={
            "screening_id": payload["screening_id"],
            "question": "What warning signs should I watch for?",
        },
    )
    assert qa_resp.status_code == 200
    qa_data = qa_resp.get_json()["data"]
    assert len(qa_data["answer"]) > 20
    assert len(qa_data["rag_sources"]) > 0

    # Test /api/history
    hist_resp = client.get("/api/history?limit=5")
    assert hist_resp.status_code == 200
    assert "no-store" in hist_resp.headers.get("Cache-Control", "")
    hist_json = hist_resp.get_json()
    assert hist_json["status"] == "success"
    matching = [r for r in hist_json["records"] if r["screening_id"] == payload["screening_id"]]
    assert len(matching) == 1
    assert matching[0]["user_id"].startswith("anon_")
