"""
DermaAgent - Explanation Agent
Combines image prediction, confidence/uncertainty, multimodal symptom context,
screening priority, RAG-retrieved medical knowledge passages, and Grad-CAM
visual explainability into a clear, structured user explanation.
"""

from pathlib import Path

CONDITION_LABELS = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevi (Mole)",
    "BCC": "Basal Cell Carcinoma",
    "AK": "Actinic Keratosis",
    "AKIEC": "Actinic Keratosis / Bowen's Disease",
    "BKL": "Benign Keratosis",
    "DF": "Dermatofibroma",
    "VASC": "Vascular Lesion",
    "SCC": "Squamous Cell Carcinoma",
}


class ExplanationAgent:
    """Builds plain-language explanations backed by RAG passages and Grad-CAM."""

    def __init__(self):
        self.name = "ExplanationAgent"

    def process(
        self,
        prediction_result=None,
        uncertainty_result=None,
        risk_result=None,
        symptom_features=None,
        rag_passages=None,
        gradcam_path=None,
    ):
        """Synthesize a readable screening explanation from all pipeline evidence."""
        prediction_result = prediction_result or {}
        uncertainty_result = uncertainty_result or {}
        risk_result = risk_result or {}
        symptom_features = symptom_features or {}
        rag_passages = list(rag_passages or [])

        raw_code = str(prediction_result.get("disease", "")).strip()
        label = CONDITION_LABELS.get(raw_code.upper(), raw_code or "Unknown")
        confidence = float(prediction_result.get("confidence", 0.0))
        alignment = prediction_result.get("multimodal_alignment", "Aligned")
        mismatch_note = prediction_result.get("mismatch_note")

        unc_level = uncertainty_result.get("uncertainty_level", "Moderate")
        top2_margin = uncertainty_result.get("top2_margin", 0.0)
        priority = risk_result.get("priority_level", "Moderate")

        symptoms = symptom_features.get("normalized_symptoms", [])
        duration = symptom_features.get("duration", "")
        body_area = symptom_features.get("body_area", "")

        context_bits = []
        if symptoms:
            context_bits.append("symptoms: " + ", ".join(s.replace("_", " ") for s in symptoms))
        if duration:
            context_bits.append(f"duration: {duration}")
        if body_area:
            context_bits.append(f"body area: {body_area}")
        context_text = "; ".join(context_bits) if context_bits else "image evidence only (no symptoms entered)"

        summary = (
            f"The screening model identified {label} ({raw_code}) as the leading candidate "
            f"with {confidence:.1f}% calibrated confidence and {unc_level.lower()} uncertainty "
            f"(top-2 margin: {top2_margin:.1f}%). Based on {context_text}, the assigned "
            f"screening priority is {priority}."
        )
        if mismatch_note:
            summary += f" Note: {mismatch_note}"
        if rag_passages:
            top_rag = rag_passages[0]
            snippet = top_rag["text"][:220].rstrip()
            if len(top_rag["text"]) > 220:
                snippet += "..."
            summary += (
                f" Reference context ({top_rag['title']} - {top_rag['section']}, "
                f"source: {top_rag['source_file']}): {snippet}"
            )

        key_points = [
            f"Leading candidate: {label} ({confidence:.1f}% confidence).",
            f"Multimodal evidence status: {alignment}.",
            f"Screening priority: {priority} ({risk_result.get('urgency_timeline', 'Routine Check')}).",
        ]
        if rag_passages:
            top_passage = rag_passages[0]
            key_points.append(
                f"Reference knowledge ({top_passage['title']} - {top_passage['section']}): "
                f"{top_passage['text'][:180].rstrip()}..."
            )

        gradcam_exists = False
        gradcam_str = None
        if gradcam_path:
            p = Path(gradcam_path)
            gradcam_exists = p.exists()
            gradcam_str = str(p)

        return {
            "agent": self.name,
            "summary": summary,
            "key_points": key_points,
            "rag_passages": rag_passages,
            "rag_sources": [f"{p['source_file']} ({p['section']})" for p in rag_passages],
            "gradcam_available": gradcam_exists,
            "gradcam_path": gradcam_str,
            "limitations": (
                "This output is an educational screening aid based on dataset patterns and retrieved reference notes. "
                "Grad-CAM highlights model attention regions rather than diagnostic proof. Consult a dermatologist for clinical diagnosis."
            ),
        }


if __name__ == "__main__":
    agent = ExplanationAgent()
    res = agent.process(
        prediction_result={"disease": "MEL", "confidence": 91.5, "multimodal_alignment": "Aligned"},
        uncertainty_result={"uncertainty_level": "Low", "top2_margin": 84.2},
        risk_result={"priority_level": "High", "urgency_timeline": "Within 1-2 Weeks"},
        symptom_features={"normalized_symptoms": ["bleeding"], "duration": "2 months", "body_area": "Back"},
    )
    print(res["summary"])
