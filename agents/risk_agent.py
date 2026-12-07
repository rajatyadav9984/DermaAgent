"""
DermaAgent - Risk & Screening Priority Agent
Assigns project-defined screening priority levels (Low, Moderate, High) from
predicted category, multimodal symptoms, uncertainty, and image quality.
"""

MALIGNANT_CLASSES = {"MEL", "MELANOMA", "BCC", "SCC"}
PRECANCEROUS_CLASSES = {"AK", "AKIEC"}
BENIGN_CLASSES = {"NV", "BKL", "DF", "VASC"}
ALARM_SYMPTOMS = {"bleeding", "change_in_size", "change_in_color", "crusting"}


class RiskAgent:
    """Computes transparent rule-based screening priority and guidance."""

    def __init__(self):
        self.name = "RiskAgent"

    def process(self, prediction_result=None, uncertainty_result=None, symptom_features=None, symptoms=None, image_quality=None):
        """Return screening priority, reasoning, urgency timeline, and disclaimer."""
        prediction_result = prediction_result or {}
        uncertainty_result = uncertainty_result or {}
        symptom_features = symptom_features or {}
        image_quality = image_quality or {}

        norm_symptoms = symptom_features.get("normalized_symptoms") or list(symptoms or [])
        symptom_set = {str(s).lower() for s in norm_symptoms}

        top_disease = str(prediction_result.get("disease", "")).upper()
        confidence = float(prediction_result.get("confidence", 0.0))
        top3 = prediction_result.get("top3", [])
        uncertainty_level = str(uncertainty_result.get("uncertainty_level", "Moderate"))
        alignment = prediction_result.get("multimodal_alignment")

        reasoning = []
        is_top_malignant = top_disease in MALIGNANT_CLASSES
        is_top_precancerous = top_disease in PRECANCEROUS_CLASSES

        malignant_in_top3 = any(
            str(item.get("class", "")).upper() in MALIGNANT_CLASSES
            and float(item.get("confidence", 0)) >= 12.0
            for item in top3
        )
        alarm_present = [s for s in sorted(ALARM_SYMPTOMS) if s in symptom_set]

        if is_top_malignant:
            priority = "High"
            urgency_timeline = "Prompt Review Recommended (Within 1-2 Weeks)"
            reasoning.append(
                f"Primary screening candidate ({top_disease}) belongs to a high-risk category ({confidence:.1f}% confidence)."
            )
            if alarm_present:
                reasoning.append(
                    f"Reported warning symptoms ({', '.join(alarm_present).replace('_', ' ')}) further warrant timely review."
                )
        elif malignant_in_top3 and (alarm_present or uncertainty_level == "High"):
            priority = "High"
            urgency_timeline = "Prompt Review Recommended (Within 1-2 Weeks)"
            reasoning.append(
                "A high-risk category appears among top differential candidates alongside warning symptoms or elevated uncertainty."
            )
        elif len(alarm_present) >= 2:
            priority = "High"
            urgency_timeline = "Prompt Review Recommended"
            reasoning.append(
                f"Multiple warning symptoms reported: {', '.join(alarm_present).replace('_', ' ')}."
            )
        elif is_top_precancerous:
            priority = "Moderate"
            urgency_timeline = "Schedule Evaluation (Within 2-4 Weeks)"
            reasoning.append(
                f"Predicted category ({top_disease}) is pre-cancerous and warrants dermatological inspection."
            )
        elif alignment == "Mismatch" or alarm_present:
            priority = "Moderate"
            urgency_timeline = "Schedule Evaluation (Within 2-4 Weeks)"
            reasoning.append(
                "Reported symptom or change flags merit in-person clinical evaluation despite a lower-risk visual candidate."
            )
        elif malignant_in_top3:
            priority = "Moderate"
            urgency_timeline = "Schedule Evaluation (Within 2-4 Weeks)"
            reasoning.append(
                "A higher-risk condition appears in Top-3 differential candidates; in-person dermoscopy is advisable."
            )
        elif uncertainty_level == "High":
            priority = "Moderate"
            urgency_timeline = "Professional Review Recommended"
            reasoning.append(
                "Prediction shows high uncertainty, so alternative conditions cannot be ruled out."
            )
        elif len(symptom_set) >= 2:
            priority = "Moderate"
            urgency_timeline = "Routine Clinical Consultation"
            reasoning.append(
                f"Multiple local symptoms reported ({', '.join(sorted(symptom_set)).replace('_', ' ')})."
            )
        else:
            priority = "Low"
            urgency_timeline = "Routine Self-Monitoring / Periodic Check"
            reasoning.append(
                f"Predicted category ({top_disease}) is typically benign with {uncertainty_level} uncertainty and no reported alarm symptoms."
            )

        if image_quality.get("is_acceptable") is False:
            reasoning.append(
                "Suboptimal image quality was detected; re-capturing a sharp, well-lit photo may refine this result."
            )

        if priority == "High":
            recommendation = (
                "Schedule an in-person evaluation with a qualified dermatologist. Share symptom duration, "
                "any recent changes, and avoid scratching or self-treating the area."
            )
        elif priority == "Moderate":
            recommendation = (
                "Arrange a non-urgent appointment with a doctor or dermatologist for an in-person skin check."
            )
        else:
            recommendation = (
                "Continue routine monitoring using the ABCDE guide (Asymmetry, Border, Color, Diameter, Evolution). "
                "Seek medical advice if the spot changes, hurts, or bleeds."
            )

        return {
            "agent": self.name,
            "priority_level": priority,
            "urgency_timeline": urgency_timeline,
            "reasoning": reasoning,
            "recommendation": recommendation,
            "alarm_symptoms_flagged": alarm_present,
            "disclaimer": (
                "DermaAgent is a preliminary screening prototype, not a diagnostic medical device. "
                "Priority tiers organize cases for review and do not represent a clinical diagnosis."
            ),
        }


if __name__ == "__main__":
    agent = RiskAgent()
    res = agent.process(
        prediction_result={"disease": "MEL", "confidence": 85.0, "top3": [{"class": "MEL", "confidence": 85.0}]},
        uncertainty_result={"uncertainty_level": "Low"},
        symptoms=["bleeding", "change_in_size"],
    )
    print(res["priority_level"], "-", res["urgency_timeline"])
