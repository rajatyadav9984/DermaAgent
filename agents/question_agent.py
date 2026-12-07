"""
DermaAgent - Adaptive Follow-up Question Agent
Generates targeted clinical follow-up questions based on missing patient context
(duration, body area, evolution), reported symptoms, and model uncertainty.
"""


class QuestionAgent:
    """Formulates short follow-up questions to refine incomplete or uncertain screening context."""

    def __init__(self):
        self.name = "QuestionAgent"

    def process(self, prediction_result=None, symptom_features=None, uncertainty_result=None, symptoms=None, patient_context=None):
        """Generate targeted follow-up questions with interactive answer fields."""
        symptom_features = symptom_features or {}
        patient_context = patient_context or {}
        uncertainty_result = uncertainty_result or {}

        norm_symptoms = symptom_features.get("normalized_symptoms") or list(symptoms or [])
        symptom_set = {str(s).lower() for s in norm_symptoms}
        duration = symptom_features.get("duration") or patient_context.get("duration", "")
        body_area = symptom_features.get("body_area") or patient_context.get("body_area", "")

        disease = str((prediction_result or {}).get("disease", "")).upper()
        needs_followup = bool(uncertainty_result.get("needs_followup", False))

        questions = []
        missing_info = []

        if not duration:
            missing_info.append("Lesion Duration")
            questions.append({
                "id": "q_duration",
                "field": "duration",
                "category": "History & Timeline",
                "question": "How long has this skin spot or lesion been present?",
                "options": ["Less than 1 month", "1 - 6 months", "More than 6 months", "Since birth"],
                "importance": "High",
                "rationale": "Newly appearing or rapidly changing spots carry higher priority than longstanding stable marks.",
            })

        if not any(s in symptom_set for s in ["change_in_size", "change_in_color"]):
            missing_info.append("Evolution / Growth History")
            questions.append({
                "id": "q_evolution",
                "field": "evolution",
                "category": "Lesion Changes",
                "question": "Have you noticed any change in size, border shape, or color over the past 1-3 months?",
                "options": ["Yes, growing or changing", "No noticeable change", "Not sure"],
                "importance": "High",
                "rationale": "Evolution (the E in ABCDE criteria) is a primary indicator of lesion progression.",
            })

        if not body_area:
            missing_info.append("Anatomical Body Location")
            questions.append({
                "id": "q_location",
                "field": "body_area",
                "category": "Anatomical Site",
                "question": "Which body area is affected?",
                "options": ["Face / Scalp", "Neck / Chest / Back", "Arm / Hand", "Leg / Foot", "Palm / Sole"],
                "importance": "Medium",
                "rationale": "Sun-exposed areas correlate more often with keratoses and carcinomas, while acral sites require specific review.",
            })

        if "itching" in symptom_set or "pain" in symptom_set:
            questions.append({
                "id": "q_discomfort_severity",
                "field": "notes",
                "category": "Symptom Pattern",
                "question": "Is the itching or pain constant, or triggered by sun exposure or clothing friction?",
                "options": ["Constant discomfort", "Triggered by friction/sun", "Mild and occasional"],
                "importance": "Medium",
                "rationale": "Pain and itching patterns help distinguish inflamed benign lesions from ulcerating lesions.",
            })
        elif len(symptom_set) == 0:
            missing_info.append("Subjective Sensations")
            questions.append({
                "id": "q_sensations",
                "field": "extra_symptoms",
                "category": "Symptoms Check",
                "question": "Does the lesion itch, hurt, crust, or bleed easily?",
                "options": ["Itching", "Bleeding", "Pain or tenderness", "None of these"],
                "importance": "Medium",
                "rationale": "Even without visible ulceration, bleeding or pain raises screening urgency.",
            })

        if "bleeding" in symptom_set or "crusting" in symptom_set:
            questions.append({
                "id": "q_bleeding_trigger",
                "field": "notes",
                "category": "Ulceration & Bleeding",
                "question": "Does the spot bleed spontaneously on its own, or only when scratched/rubbed?",
                "options": ["Bleeds spontaneously", "Only after friction/scratching"],
                "importance": "High",
                "rationale": "Spontaneous bleeding or a non-healing crusted sore is an important warning sign.",
            })

        if disease in {"MEL", "MELANOMA"}:
            questions.append({
                "id": "q_melanoma_risk",
                "field": "notes",
                "category": "Risk Background",
                "question": "Is there any personal or family history of melanoma or numerous atypical moles?",
                "options": ["Yes, family/personal history", "No known history", "Unsure"],
                "importance": "High",
                "rationale": "Genetic predisposition and multiple moles increase melanoma screening priority.",
            })
        elif disease in {"BCC", "SCC", "AK", "AKIEC"}:
            questions.append({
                "id": "q_sun_history",
                "field": "notes",
                "category": "Sun Exposure History",
                "question": "Have you had significant lifetime sun exposure or severe sunburns in the past?",
                "options": ["Frequent sun exposure", "Moderate sun exposure", "Minimal exposure"],
                "importance": "Medium",
                "rationale": "Cumulative UV radiation is a major contributor to actinic keratosis and keratinocyte lesions.",
            })

        if needs_followup:
            summary_prompt = (
                f"Uncertainty or missing context detected. Answering these {len(questions)} short follow-up "
                "questions can refine your multimodal screening summary."
            )
        else:
            summary_prompt = (
                f"Prepared {len(questions)} clinical follow-up questions to share with a healthcare provider "
                "or use to refine your screening record."
            )

        return {
            "agent": self.name,
            "total_questions": len(questions),
            "questions": questions,
            "missing_information": missing_info,
            "followup_recommended": needs_followup or len(missing_info) > 0,
            "summary_prompt": summary_prompt,
        }


if __name__ == "__main__":
    agent = QuestionAgent()
    res = agent.process(
        prediction_result={"disease": "SCC", "confidence": 65.0},
        symptom_features={"normalized_symptoms": ["bleeding", "itching"]},
        uncertainty_result={"needs_followup": True},
    )
    print(f"Generated {res['total_questions']} questions")
