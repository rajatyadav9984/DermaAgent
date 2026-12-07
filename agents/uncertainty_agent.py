"""
DermaAgent - Uncertainty Assessment Agent
Evaluates predictive Shannon entropy, normalized entropy, and top-2 probability
margin to identify weak or ambiguous evidence and trigger follow-up questions.
"""

from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from uncertainty import calculate_entropy, normalize_entropy, get_uncertainty_level


class UncertaintyAgent:
    """Computes predictive uncertainty, ambiguity margin, and reliability advisory."""

    def __init__(self, margin_threshold=20.0):
        self.name = "UncertaintyAgent"
        self.margin_threshold = margin_threshold

    def process(self, probabilities=None, num_classes=7, top3=None, multimodal_alignment=None, image_quality=None):
        """
        Compute entropy, top-2 margin, ambiguity flag, and reliability advisory.
        Accepts either a PyTorch probability tensor or precomputed top3 list.
        """
        if probabilities is not None:
            entropy_t = calculate_entropy(probabilities)
            norm_t = normalize_entropy(entropy_t, num_classes=num_classes)
            entropy_val = round(float(entropy_t.item()), 4)
            norm_val = round(float(norm_t.item()), 4)
            uncertainty_level = get_uncertainty_level(norm_val)
        else:
            entropy_val = 0.0
            norm_val = 0.0
            uncertainty_level = "Moderate"

        top3 = top3 or []
        if len(top3) >= 2:
            top2_margin = round(float(top3[0]["confidence"]) - float(top3[1]["confidence"]), 2)
        elif len(top3) == 1:
            top2_margin = round(float(top3[0]["confidence"]), 2)
        else:
            top2_margin = 0.0

        is_ambiguous = (top2_margin < self.margin_threshold) or (uncertainty_level == "High")
        has_mismatch = (multimodal_alignment == "Mismatch")
        poor_image = bool(image_quality and image_quality.get("is_acceptable") is False)

        # Escalate uncertainty level if visual & symptom signals conflict or image is poor
        if (has_mismatch or poor_image) and uncertainty_level == "Low":
            uncertainty_level = "Moderate"

        needs_followup = bool(is_ambiguous or has_mismatch or uncertainty_level != "Low")

        if uncertainty_level == "Low" and not has_mismatch:
            advisory = "Model prediction has relatively low uncertainty and clear separation from competing classes."
        elif uncertainty_level == "Moderate" or has_mismatch:
            if has_mismatch:
                advisory = "Image prediction and reported symptoms partially conflict. Additional context or clinical review is recommended."
            else:
                advisory = "Model prediction has moderate uncertainty or close competing candidates. Follow-up details and review are recommended."
        else:
            advisory = "Model prediction has high uncertainty. Medical professional evaluation is strongly recommended."

        return {
            "agent": self.name,
            "entropy": entropy_val,
            "normalized_score": norm_val,
            "top2_margin": top2_margin,
            "is_ambiguous": is_ambiguous,
            "needs_followup": needs_followup,
            "uncertainty_level": uncertainty_level,
            "advisory": advisory,
        }


if __name__ == "__main__":
    agent = UncertaintyAgent()
    probs = torch.tensor([[0.91, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01]])
    print(agent.process(probs, num_classes=7, top3=[{"class": "akiec", "confidence": 91.0}, {"class": "bkl", "confidence": 3.0}]))
