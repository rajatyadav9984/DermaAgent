"""
DermaAgent - Multi-Agent Orchestrator
Coordinates all seven specialized agents, the RAG knowledge retriever, and Grad-CAM
explainability into a shared-state screening workflow.
"""

from pathlib import Path
import sys
import threading

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from agents.image_quality_agent import ImageQualityAgent
from agents.symptom_agent import SymptomAgent
from agents.disease_screening_agent import DiseaseScreeningAgent
from agents.uncertainty_agent import UncertaintyAgent
from agents.question_agent import QuestionAgent
from agents.risk_agent import RiskAgent
from agents.explanation_agent import ExplanationAgent
from rag.retriever import RAGRetriever
from gradcam import generate_gradcam


class DermaOrchestrator:
    """Shared-state coordinator for the DermaAgent screening pipeline."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.image_quality_agent = ImageQualityAgent()
        self.symptom_agent = SymptomAgent()
        self.disease_screening_agent = DiseaseScreeningAgent.get_instance()
        self.uncertainty_agent = UncertaintyAgent()
        self.question_agent = QuestionAgent()
        self.risk_agent = RiskAgent()
        self.explanation_agent = ExplanationAgent()
        self.rag_retriever = RAGRetriever()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def run_screening(
        self,
        image_path,
        model_type="auto",
        symptoms=None,
        duration=None,
        body_area=None,
        description=None,
        followup_answers=None,
        generate_heatmap=True,
        allow_low_quality=False,
    ):
        """Execute the full multimodal screening workflow with RAG and Grad-CAM."""
        image_path = Path(image_path)

        # 1. Image Quality Analysis
        image_quality = self.image_quality_agent.process(image_path)

        # 2. Symptom & Context Analysis
        symptom_features = self.symptom_agent.process(
            symptoms=symptoms,
            duration=duration,
            body_area=body_area,
            description=description,
            followup_answers=followup_answers,
        )

        # Halt forced prediction if image quality is unacceptable
        if not image_quality.get("is_acceptable", False) and not allow_low_quality:
            rag_passages = self.rag_retriever.retrieve(
                query="image quality blurry dark lighting screening limitations",
                top_k=2,
            )
            return {
                "image_path": str(image_path),
                "model_type": "ham10000" if model_type == "auto" else model_type,
                "num_classes": 7,
                "reupload_required": True,
                "image_quality": image_quality,
                "symptom_analysis": symptom_features,
                "prediction": None,
                "reliability": {
                    "agent": self.uncertainty_agent.name,
                    "entropy": None,
                    "normalized_score": None,
                    "top2_margin": None,
                    "is_ambiguous": True,
                    "needs_followup": True,
                    "uncertainty_level": "High",
                    "advisory": image_quality.get("advisory", "Image quality is insufficient for reliable screening."),
                },
                "clinical_questions": {
                    "agent": self.question_agent.name,
                    "total_questions": 0,
                    "questions": [],
                    "missing_information": ["Clear Skin Photograph"],
                    "followup_recommended": True,
                    "summary_prompt": "Please upload a clearer, well-focused skin photograph to continue screening.",
                },
                "risk_assessment": {
                    "agent": self.risk_agent.name,
                    "priority_level": "Moderate",
                    "urgency_timeline": "Re-upload Clear Image Required",
                    "reasoning": image_quality.get("issues", ["Image quality check failed."]),
                    "recommendation": "Capture a sharp, well-lit close-up photo of the skin area without flash glare or motion blur.",
                    "alarm_symptoms_flagged": symptom_features.get("alarm_flags", []),
                    "disclaimer": "Derma Agent is an educational and preliminary skin screening prototype. It does not provide medical diagnoses and is not a substitute for professional medical advice.",
                },
                "rag_knowledge": rag_passages,
                "explainability": {
                    "agent": self.explanation_agent.name,
                    "summary": (
                        "Screening was paused because the uploaded image failed quality checks "
                        f"({'; '.join(image_quality.get('issues', [])) or 'suboptimal clarity'}). "
                        "Rather than forcing an unreliable classification, please upload a clearer photograph."
                    ),
                    "key_points": image_quality.get("issues", []),
                    "rag_passages": rag_passages,
                    "rag_sources": [f"{p['source_file']} ({p['section']})" for p in rag_passages],
                    "generation_mode": "quality_gate",
                    "gradcam_available": False,
                    "gradcam_path": None,
                    "limitations": "Derma Agent is an educational and preliminary skin screening prototype. It does not provide medical diagnoses and is not a substitute for professional medical advice.",
                },
            }

        # 3. Disease Screening + Multimodal Fusion
        screening_out = self.disease_screening_agent.process(
            image_path=image_path,
            model_type=model_type,
            symptom_features=symptom_features,
        )

        probs_tensor = screening_out.pop("probabilities_tensor", None)
        model_instance = screening_out.pop("_model_instance", None)
        class_names = screening_out.pop("_class_names", None)

        prediction_summary = {
            "agent": screening_out["agent"],
            "disease": screening_out["disease"],
            "confidence": screening_out["confidence"],
            "top3": screening_out["top3"],
            "multimodal_alignment": screening_out["multimodal_alignment"],
            "mismatch_note": screening_out["mismatch_note"],
        }

        # 4. Uncertainty Assessment
        uncertainty = self.uncertainty_agent.process(
            probabilities=probs_tensor,
            num_classes=screening_out["num_classes"],
            top3=screening_out["top3"],
            multimodal_alignment=screening_out["multimodal_alignment"],
            image_quality=image_quality,
        )

        # 5. Adaptive Follow-up Question Generation
        clinical_questions = self.question_agent.process(
            prediction_result=prediction_summary,
            symptom_features=symptom_features,
            uncertainty_result=uncertainty,
        )

        # 6. Risk & Screening Priority Assessment
        risk_assessment = self.risk_agent.process(
            prediction_result=prediction_summary,
            uncertainty_result=uncertainty,
            symptom_features=symptom_features,
            image_quality=image_quality,
        )

        # 7. Grad-CAM Explainability Heatmap
        gradcam_path = None
        if generate_heatmap and model_instance is not None:
            try:
                gradcam_path = generate_gradcam(
                    image_path,
                    model_instance=model_instance,
                    class_names=class_names,
                )
            except Exception as err:
                print(f"[WARNING] Grad-CAM generation failed: {err}")

        # 8. RAG Knowledge Retrieval
        query_parts = [
            prediction_summary["disease"],
            " ".join(s.replace("_", " ") for s in symptom_features["normalized_symptoms"]),
            symptom_features["body_area"],
            symptom_features["duration"],
            symptom_features["description"],
        ]
        if uncertainty["uncertainty_level"] != "Low":
            query_parts.append("uncertainty image quality screening limitations")
        rag_query = " ".join(part for part in query_parts if part).strip()

        rag_passages = self.rag_retriever.retrieve(
            query=rag_query,
            top_k=3,
            condition_hint=prediction_summary["disease"],
        )

        # 9. Final Explanation Synthesis
        explainability = self.explanation_agent.process(
            prediction_result=prediction_summary,
            uncertainty_result=uncertainty,
            risk_result=risk_assessment,
            symptom_features=symptom_features,
            rag_passages=rag_passages,
            gradcam_path=gradcam_path,
        )

        return {
            "image_path": str(image_path),
            "model_type": screening_out["model_type"],
            "num_classes": screening_out["num_classes"],
            "reupload_required": False,
            "image_quality": image_quality,
            "symptom_analysis": symptom_features,
            "prediction": prediction_summary,
            "reliability": uncertainty,
            "clinical_questions": clinical_questions,
            "risk_assessment": risk_assessment,
            "rag_knowledge": rag_passages,
            "explainability": explainability,
        }

    def run(
        self,
        prediction_result,
        uncertainty_result,
        gradcam_path,
        image_path=None,
        symptoms=None,
        patient_context=None,
    ):
        """Compatibility runner for standalone ml/predict.py calls."""
        patient_context = patient_context or {}
        image_quality = (
            self.image_quality_agent.process(image_path)
            if image_path
            else {"agent": self.image_quality_agent.name, "is_acceptable": True, "quality_score": 100.0}
        )
        symptom_features = self.symptom_agent.process(
            symptoms=symptoms,
            duration=patient_context.get("duration"),
            body_area=patient_context.get("body_area"),
        )
        uncertainty = self.uncertainty_agent.process(
            probabilities=None,
            top3=prediction_result.get("top3"),
            image_quality=image_quality,
        )
        uncertainty.update({
            "entropy": uncertainty_result.get("entropy", 0.0),
            "normalized_score": uncertainty_result.get("normalized_score", 0.0),
            "uncertainty_level": uncertainty_result.get("uncertainty_level", uncertainty["uncertainty_level"]),
        })
        clinical_questions = self.question_agent.process(
            prediction_result=prediction_result,
            symptom_features=symptom_features,
            uncertainty_result=uncertainty,
        )
        risk_assessment = self.risk_agent.process(
            prediction_result=prediction_result,
            uncertainty_result=uncertainty,
            symptom_features=symptom_features,
            image_quality=image_quality,
        )
        rag_passages = self.rag_retriever.retrieve(
            query=str(prediction_result.get("disease", "")),
            top_k=3,
            condition_hint=prediction_result.get("disease"),
        )
        explainability = self.explanation_agent.process(
            prediction_result=prediction_result,
            uncertainty_result=uncertainty,
            risk_result=risk_assessment,
            symptom_features=symptom_features,
            rag_passages=rag_passages,
            gradcam_path=gradcam_path,
        )

        return {
            "image_quality": image_quality,
            "symptom_analysis": symptom_features,
            "prediction": {
                "agent": "DiseaseScreeningAgent",
                "disease": prediction_result["disease"],
                "confidence": prediction_result["confidence"],
                "top3": prediction_result["top3"],
                "multimodal_alignment": "Aligned",
            },
            "reliability": uncertainty,
            "clinical_questions": clinical_questions,
            "risk_assessment": risk_assessment,
            "rag_knowledge": rag_passages,
            "explainability": explainability,
        }

    def answer_question(self, question, disease=None, symptom_context=None):
        """Retrieve relevant RAG passages and answer a user follow-up question about a condition."""
        question_clean = str(question or "").strip()
        symptom_context = symptom_context or {}
        query_parts = [str(disease or "").strip(), question_clean]
        query_parts.extend(str(s).replace("_", " ") for s in symptom_context.get("normalized_symptoms", []))
        rag_query = " ".join(p for p in query_parts if p).strip()

        rag_passages = self.rag_retriever.retrieve(
            query=rag_query,
            top_k=3,
            condition_hint=disease,
        )
        return self.explanation_agent.answer_question(
            question=question_clean,
            disease=disease,
            rag_passages=rag_passages,
            symptom_features=symptom_context,
        )
