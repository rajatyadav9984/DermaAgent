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
from uncertainty import calculate_entropy, normalize_entropy, get_uncertainty_level


def test_uncertainty_math():
    """Validate entropy and uncertainty level bounds."""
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


def test_disease_screening_agent_models():
    """Verify DiseaseScreeningAgent loads HAM10000 and ISIC 2019 models."""
    agent = DiseaseScreeningAgent.get_instance()
    assert "ham10000" in agent.models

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
    assert res["compatibility_scores"]["AK"] > 0.5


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
    """Verify RAGRetriever indexes documents and retrieves relevant passages."""
    retriever = RAGRetriever()
    assert retriever.document_count() >= 9
    hits = retriever.retrieve("melanoma irregular border bleeding", top_k=3, condition_hint="MEL")
    assert len(hits) == 3
    assert hits[0]["source_file"] == "melanoma.md"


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
