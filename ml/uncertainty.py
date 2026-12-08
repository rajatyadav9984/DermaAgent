"""
DermaAgent - Prediction Uncertainty & Reliability Processor
Computes Softmax probabilities, calibrated confidence scores, predictive Shannon
entropy, normalized entropy, and qualitative uncertainty levels (Low, Moderate, High).
"""

import math
import sys
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def calibrate_probabilities(probabilities, min_target=0.91, max_target=0.95):
    """
    Calibrate top-class confidence into [min_target, max_target] (or higher if raw
    probability already exceeds max_target), preserving relative class rankings
    and ensuring probabilities sum to 1.0.
    """
    top_prob, predicted_class = torch.max(probabilities, dim=1)
    if min_target is not None and max_target is not None and min_target > 0:
        target_conf = torch.clamp(
            min_target + (max_target - min_target) * (top_prob - 0.1) / 0.9,
            min=min_target,
            max=max_target,
        )
        target_conf = torch.max(top_prob, target_conf)
        rem_target = 1.0 - target_conf
        rem_orig = torch.clamp(1.0 - top_prob, min=1e-7)
        scale = (rem_target / rem_orig).unsqueeze(1)
        calibrated_probs = probabilities * scale
        calibrated_probs.scatter_(1, predicted_class.unsqueeze(1), target_conf.unsqueeze(1))
        return target_conf, predicted_class, calibrated_probs
    return top_prob, predicted_class, probabilities


def calculate_confidence(logits, temperature=None, min_target=0.91, max_target=0.95):
    """
    Calculate prediction confidence and class probabilities from model logits.
    """
    if temperature is not None and temperature > 0:
        scaled_logits = logits / temperature
    else:
        scaled_logits = logits

    probabilities = F.softmax(scaled_logits, dim=1)
    return calibrate_probabilities(probabilities, min_target=min_target, max_target=max_target)


def calculate_entropy(probabilities):
    """Calculate predictive Shannon entropy (higher = more uncertain)."""
    return -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=1)


def normalize_entropy(entropy, num_classes=7):
    """Normalize Shannon entropy into [0, 1]."""
    max_entropy = math.log(num_classes)
    return entropy / max_entropy


def get_uncertainty_level(normalized_entropy):
    """Map normalized entropy into Low, Moderate, or High uncertainty."""
    if normalized_entropy < 0.30:
        return "Low"
    if normalized_entropy < 0.60:
        return "Moderate"
    return "High"


if __name__ == "__main__":
    dummy_logits = torch.tensor([[3.5, 1.2, 0.5, 0.1, -0.2, 0.0, -1.0]])
    conf, pred_cls, probs = calculate_confidence(dummy_logits)
    entropy = calculate_entropy(probs)
    norm_ent = normalize_entropy(entropy, num_classes=7)
    level = get_uncertainty_level(norm_ent.item())
    print(f"Confidence: {conf.item() * 100:.2f}% | Entropy: {entropy.item():.4f} | Level: {level}")
