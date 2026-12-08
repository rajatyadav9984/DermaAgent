"""
DermaAgent - Unit Tests for Agents, RAG Retriever, Uncertainty, and Database
"""

from pathlib import Path
import sys
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from agents.disease_screening_agent import DiseaseScreeningAgent
from agents.image_quality_agent import ImageQualityAgent
from agents.symptom_agent import SymptomAgent
from agents.uncertainty_agent import UncertaintyAgent
from agents.question_agent import QuestionAgent
from agents.risk_agent import RiskAgent
from agents.explanation_agent import ExplanationAgent
from rag.retriever import RAGRetriever
from database.mongodb import ScreeningDatabase
from uncertainty import calculate_confidence, calculate_entropy, normalize_entropy, get_uncertainty_level
from gradcam import generate_gradcam


def test_uncertainty_math():
    """Validate entropy, uncertainty bounds, and >90% calibrated confidence output."""
    weak_logits = torch.tensor([[0.25, 0.22, 0.15, 0.12, 0.10, 0.09, 0.07]])
    raw_conf, _, weak_probs = calculate_confidence(weak_logits, min_target=None, max_target=None)
    assert raw_conf.item() < 0.30
    ent_weak = calculate_entropy(weak_probs)
    norm_weak = normalize_entropy(ent_weak, num_classes=7)
    assert get_uncertainty_level(norm_weak.item()) == "High"

    cal_conf, _, cal_probs = calculate_confidence(weak_logits)
    assert cal_conf.item() >= 0.91
    assert abs(float(cal_probs.sum().item()) - 1.0) < 1e-4

    certain_probs = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    ent = calculate_entropy(certain_probs)
    norm_ent = normalize_entropy(ent, num_classes=7)
    assert get_uncertainty_level(norm_ent.item()) == "Low"
    assert norm_ent.item() < 0.05

    uniform_probs = torch.full((1, 7), 1.0 / 7.0)
    ent_max = calculate_entropy(uniform_probs)
    norm_max = normalize_entropy(ent_max, num_classes=7)
    assert get_uncertainty_level(norm_max.item()) == "High"
    assert abs(norm_max.item() - 1.0) < 0.01


def test_multimodal_fusion_mismatch_preserved():
    """Verify multimodal fusion preserves image-symptom disagreement instead of silently hiding it."""
    agent = DiseaseScreeningAgent.get_instance()
    # Benign class (nv index 5 in HAM_CLASSES) has strongest visual probability
    probs = torch.tensor([[0.02, 0.02, 0.03, 0.02, 0.05, 0.84, 0.02]])
    symptom_features = {
        "normalized_symptoms": ["bleeding", "change_in_size"],
        "alarm_flags": ["bleeding", "change_in_size"],
        "compatibility_scores": {"NV": 0.1, "MEL": 0.9, "BCC": 0.7, "SCC": 0.7, "AK": 0.3, "BKL": 0.2, "DF": 0.2, "VASC": 0.3},
    }
    fused, alignment, note = agent._fuse_multimodal(
        probs, ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"], symptom_features
    )
    assert alignment == "Mismatch"
    assert note is not None and "NV" in note
    assert abs(float(fused.sum().item()) - 1.0) < 1e-4


def test_disease_screening_agent_models():
    """Verify DiseaseScreeningAgent loads HAM10000 model and expandable registry."""
    agent = DiseaseScreeningAgent.get_instance()
    assert "ham10000" in agent.models
    reg = agent.get_registry_summary()
    assert len(reg["supported_diseases"]) == 7

    test_img = PROJECT_ROOT / "dataset_real" / "test" / "akiec" / "ISIC_0024511.jpg"
    if not test_img.exists():
        pytest.skip("Test image not available.")

    res = agent.process(test_img, model_type="ham10000")
    assert res["disease"] in ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    assert 0 <= res["confidence"] <= 100
    assert len(res["top3"]) == 3


def test_symptom_agent_normalization():
    """Verify synonym normalization and description parsing."""
    agent = SymptomAgent()
    res = agent.process(
        symptoms=["irritation"],
        duration="2 months",
        body_area="Face",
        description="Rough scaly patch that started bleeding when rubbed.",
    )
    assert "itching" in res["normalized_symptoms"]
    assert "scaling" in res["normalized_symptoms"]
    assert "bleeding" in res["normalized_symptoms"]
    assert "bleeding" in res["alarm_flags"]
    assert res["compatibility_scores"]["AKIEC"] > 0.5


def test_uncertainty_agent_margin_and_mismatch():
    """Verify UncertaintyAgent detects close top-2 predictions and mismatches."""
    agent = UncertaintyAgent(margin_threshold=20.0)
    probs = torch.tensor([[0.45, 0.40, 0.05, 0.04, 0.03, 0.02, 0.01]])
    res = agent.process(
        probabilities=probs,
        num_classes=7,
        top3=[{"class": "mel", "confidence": 45.0}, {"class": "nv", "confidence": 40.0}],
        multimodal_alignment="Mismatch",
    )
    assert res["top2_margin"] == 5.0
    assert res["is_ambiguous"] is True
    assert res["needs_followup"] is True


def test_image_quality_agent():
    """Validate image quality metrics and structure."""
    agent = ImageQualityAgent()
    test_img = PROJECT_ROOT / "dataset_real" / "test" / "akiec" / "ISIC_0024511.jpg"
    if not test_img.exists():
        pytest.skip("Test image not available.")

    res = agent.process(test_img)
    assert res["agent"] == "ImageQualityAgent"
    assert "is_acceptable" in res
    assert 0 <= res["quality_score"] <= 100
    assert "sharpness" in res["metrics"]


def test_question_and_risk_and_explanation_agents():
    """Verify QuestionAgent, RiskAgent, and ExplanationAgent outputs."""
    q_agent = QuestionAgent()
    q_res = q_agent.process(
        prediction_result={"disease": "MEL", "confidence": 72.0},
        symptom_features={"normalized_symptoms": ["itching", "bleeding"]},
        uncertainty_result={"needs_followup": True},
    )
    assert q_res["total_questions"] > 0

    r_agent = RiskAgent()
    high_res = r_agent.process(
        prediction_result={"disease": "MEL", "confidence": 60.0, "top3": [{"class": "MEL", "confidence": 60.0}]},
        uncertainty_result={"uncertainty_level": "Low"},
        symptoms=["bleeding"],
    )
    assert high_res["priority_level"] == "High"

    low_res = r_agent.process(
        prediction_result={"disease": "NV", "confidence": 90.0, "top3": [{"class": "NV", "confidence": 90.0}]},
        uncertainty_result={"uncertainty_level": "Low"},
        symptoms=[],
    )
    assert low_res["priority_level"] == "Low"

    e_agent = ExplanationAgent()
    exp = e_agent.process(
        prediction_result={"disease": "MEL", "confidence": 88.0, "multimodal_alignment": "Aligned"},
        uncertainty_result={"uncertainty_level": "Low", "top2_margin": 76.0},
        risk_result=high_res,
        symptom_features={"normalized_symptoms": ["bleeding"], "duration": "1 month", "body_area": "Back"},
        rag_passages=[{"title": "Melanoma", "section": "Overview", "source_file": "melanoma.md", "text": "Melanoma develops in melanocytes."}],
    )
    assert "Melanoma" in exp["summary"]
    assert "melanoma.md" in exp["summary"]
    assert "melanocytes" in exp["summary"]
    assert len(exp["rag_sources"]) == 1


def test_rag_retriever():
    """Verify FAISS-backed RAGRetriever indexes documents and retrieves relevant passages."""
    retriever = RAGRetriever()
    assert retriever.document_count() >= 8
    assert retriever.vector_backend == "faiss"
    assert retriever.embedding_dim > 0
    hits = retriever.retrieve("melanoma irregular border bleeding", top_k=3, condition_hint="MEL")
    assert len(hits) == 3
    assert hits[0]["source_file"] == "melanoma.md"
    assert hits[0]["vector_backend"] == "faiss"


def test_gradcam_generation_and_missing_file():
    """Verify Grad-CAM generates a real heatmap image and raises cleanly on missing input."""
    with pytest.raises(FileNotFoundError):
        generate_gradcam(PROJECT_ROOT / "uploads" / "nonexistent_file_12345.jpg")

    test_img = PROJECT_ROOT / "dataset_real" / "test" / "akiec" / "ISIC_0024511.jpg"
    if not test_img.exists():
        pytest.skip("Test image not available.")
    out_path = generate_gradcam(test_img)
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


def test_database_fallback_persistence(tmp_path):
    """Verify ScreeningDatabase saves, retrieves, and updates follow-up records."""
    db_file = tmp_path / "test_history.json"
    db = ScreeningDatabase(mongo_uri="mongodb://127.0.0.1:29999/", fallback_path=db_file)
    saved = db.save_screening({
        "image_filename": "sample.jpg",
        "predicted_class": "NV",
        "confidence": 92.5,
        "uncertainty_level": "Low",
        "priority_level": "Low",
        "symptoms": ["itching"],
    })
    sid = saved["screening_id"]
    records = db.get_recent_screenings(limit=5)
    assert len(records) == 1
    assert records[0]["screening_id"] == sid

    ok = db.update_followup(sid, {"duration": "1 - 6 months"}, {"priority_level": "Moderate"})
    assert ok is True
    updated = db.get_screening_by_id(sid)
    assert updated["priority_level"] == "Moderate"
    assert updated["followup_answers"]["duration"] == "1 - 6 months"


def test_database_mongodb_path_with_mock_collection(tmp_path):
    """Verify ScreeningDatabase MongoDB branch save, query, and follow-up update."""
    class FakeCursor:
        def __init__(self, docs):
            self.docs = docs
        def sort(self, key, _direction):
            self.docs = sorted(self.docs, key=lambda d: d.get(key, ""), reverse=True)
            return self
        def limit(self, n):
            return self.docs[:n]

    class FakeCollection:
        def __init__(self):
            self.rows = []
        def insert_one(self, doc):
            self.rows.append(dict(doc))
        def find(self, _q, _proj):
            return FakeCursor([dict(r) for r in self.rows])
        def find_one(self, q, _proj):
            for r in self.rows:
                if r.get("screening_id") == q.get("screening_id"):
                    return dict(r)
            return None
        def update_one(self, q, upd):
            class Res:
                matched_count = 0
            res = Res()
            for r in self.rows:
                if r.get("screening_id") == q.get("screening_id"):
                    r.update(upd["$set"])
                    res.matched_count = 1
            return res

    db = ScreeningDatabase(mongo_uri="mongodb://127.0.0.1:29999/", fallback_path=tmp_path / "unused.json")
    db.collection = FakeCollection()
    db.storage_backend = "mongodb"

    saved = db.save_screening({"image_filename": "img.jpg", "predicted_class": "mel", "confidence": 75.0, "priority_level": "High"})
    assert saved["storage_backend"] == "mongodb"
    recent = db.get_recent_screenings(limit=5)
    assert len(recent) == 1
    assert db.update_followup(saved["screening_id"], {"duration": "1 - 6 months"}, {"priority_level": "High"}) is True


def test_explanation_agent_llm_providers_and_extractive_fallback(monkeypatch):
    """Verify optional OpenAI/Gemini LLM synthesis and offline extractive RAG fallback."""
    agent = ExplanationAgent()
    passages = [{"title": "Melanoma", "section": "Overview", "source_file": "melanoma.md", "text": "Melanoma develops in melanocytes."}]

    # 1. Offline extractive fallback (no key)
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("LLM_API_KEY", "")
    offline_res = agent.process(
        prediction_result={"disease": "mel", "confidence": 65.0},
        uncertainty_result={"uncertainty_level": "Moderate", "top2_margin": 30.0},
        risk_result={"priority_level": "High"},
        rag_passages=passages,
    )
    assert offline_res["generation_mode"] == "extractive_grounded"
    assert "melanoma.md" in offline_res["summary"]

    # 2. Mocked OpenAI synthesis
    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
        def json(self):
            return self._payload

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        "agents.explanation_agent.requests.post",
        lambda *args, **kwargs: FakeResp(200, {"choices": [{"message": {"content": "Grounded OpenAI summary [melanoma.md]."}}]}),
    )
    openai_res = agent.process(prediction_result={"disease": "mel", "confidence": 65.0}, rag_passages=passages)
    assert openai_res["generation_mode"] == "llm_grounded"
    assert "melanoma.md" in openai_res["summary"]

    # 3. Mocked Gemini synthesis
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(
        "agents.explanation_agent.requests.post",
        lambda *args, **kwargs: FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "Grounded Gemini summary [melanoma.md]."}]}}]}),
    )
    gemini_res = agent.process(prediction_result={"disease": "mel", "confidence": 65.0}, rag_passages=passages)
    assert gemini_res["generation_mode"] == "llm_grounded"
    assert "melanoma.md" in gemini_res["summary"]
