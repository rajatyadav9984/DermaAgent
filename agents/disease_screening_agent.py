"""
DermaAgent - Disease Screening Agent
Manages cached ResNet18 skin lesion models (HAM10000 7-class and ISIC 2019 8-class),
performs image-based screening, and executes multimodal fusion with structured symptom
compatibility scores while detecting image-symptom disagreements.
"""

from pathlib import Path
import sys
import threading
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from uncertainty import calculate_confidence

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
ISIC_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224
INFERENCE_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

BENIGN_SET = {"NV", "BKL", "DF", "VASC"}


class DiseaseScreeningAgent:
    """Runs CNN skin lesion screening and multimodal evidence fusion."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.name = "DiseaseScreeningAgent"
        self.device = DEVICE
        self.models = {}
        self._load_baseline_model()
        self.load_isic_model_if_available()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _resolve_baseline_path(self):
        primary = PROJECT_ROOT / "model" / "skin_model.pth"
        fallback = PROJECT_ROOT / "model" / "real_skin_disease_model.pth"
        if primary.exists():
            return primary
        return fallback

    def _load_baseline_model(self):
        """Load and cache the 7-class baseline ResNet18 model."""
        model_path = self._resolve_baseline_path()
        if not model_path.exists():
            print(f"[WARNING] Baseline model not found at {model_path}")
            return

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(HAM_CLASSES))

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        self.models["ham10000"] = model

    def load_isic_model_if_available(self):
        """Load the 8-class ISIC 2019 model if checkpoint exists."""
        model_path = PROJECT_ROOT / "model" / "isic2019_skin_disease_model.pth"
        if model_path.exists() and "isic2019" not in self.models:
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(ISIC_CLASSES))

            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            state_dict = (
                checkpoint["model_state_dict"]
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
                else checkpoint
            )
            model.load_state_dict(state_dict)
            model = model.to(self.device)
            model.eval()
            self.models["isic2019"] = model

    def _select_model(self, model_type):
        if model_type == "isic2019":
            self.load_isic_model_if_available()
            if "isic2019" in self.models:
                return self.models["isic2019"], ISIC_CLASSES, "isic2019"
        if "ham10000" not in self.models:
            self._load_baseline_model()
        return self.models.get("ham10000"), HAM_CLASSES, "ham10000"

    def _fuse_multimodal(self, image_probs, class_names, symptom_features):
        """
        Combine image probabilities with symptom compatibility scores and detect
        cases where visual and symptom evidence point in different directions.
        """
        if not symptom_features or not symptom_features.get("normalized_symptoms"):
            return image_probs, "Image-Only (No Symptoms Provided)", None

        compat_map = symptom_features.get("compatibility_scores", {})
        alarm_flags = symptom_features.get("alarm_flags", [])

        # Softly weight probabilities by symptom compatibility (88% visual, 12% symptom prior)
        compat_vec = torch.tensor(
            [compat_map.get(c.upper(), 0.5) for c in class_names],
            dtype=image_probs.dtype,
            device=image_probs.device,
        ).unsqueeze(0)

        fused = 0.88 * image_probs + 0.12 * (image_probs * (0.6 + 0.8 * compat_vec))
        fused = fused / torch.clamp(fused.sum(dim=1, keepdim=True), min=1e-8)

        top_idx = torch.argmax(image_probs, dim=1).item()
        top_class = class_names[top_idx].upper()
        top_compat = compat_map.get(top_class, 0.5)

        mismatch_note = None
        if top_class in BENIGN_SET and len(alarm_flags) >= 1:
            alignment = "Mismatch"
            mismatch_note = (
                f"Visual model favored a benign category ({top_class}), while reported symptoms "
                f"({', '.join(alarm_flags).replace('_', ' ')}) suggest active lesion change."
            )
        elif top_compat < 0.35:
            alignment = "Partial"
            mismatch_note = "Reported symptom context has weak compatibility with the primary visual class."
        else:
            alignment = "Aligned"

        return fused, alignment, mismatch_note

    def process(self, image_path, model_type="auto", symptom_features=None):
        """Run CNN screening and optional multimodal fusion for an image."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        model, class_names, active_type = self._select_model(model_type)
        if model is None:
            raise RuntimeError("No skin disease classification model is currently loaded.")

        image = Image.open(image_path).convert("RGB")
        tensor = INFERENCE_TRANSFORMS(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = model(tensor)
            temp = 0.45 if active_type == "ham10000" else 0.5
            _, _, image_probs = calculate_confidence(logits, temperature=temp)

        fused_probs, alignment, mismatch_note = self._fuse_multimodal(
            image_probs, class_names, symptom_features
        )

        top_prob, pred_class_tensor = torch.max(fused_probs, dim=1)
        pred_index = pred_class_tensor.item()
        pred_disease = class_names[pred_index]
        confidence = round(top_prob.item() * 100, 2)

        k = min(3, len(class_names))
        top_probs, top_indices = torch.topk(fused_probs, k=k, dim=1)
        top3 = [
            {
                "class": class_names[idx.item()],
                "confidence": round(prob.item() * 100, 2),
            }
            for prob, idx in zip(top_probs[0], top_indices[0])
        ]

        return {
            "agent": self.name,
            "disease": pred_disease,
            "confidence": confidence,
            "top3": top3,
            "probabilities_tensor": fused_probs,
            "model_type": active_type,
            "num_classes": len(class_names),
            "multimodal_alignment": alignment,
            "mismatch_note": mismatch_note,
            "_model_instance": model,
            "_class_names": class_names,
        }


if __name__ == "__main__":
    agent = DiseaseScreeningAgent.get_instance()
    sample = PROJECT_ROOT / "dataset_real" / "test" / "akiec" / "ISIC_0024511.jpg"
    if sample.exists():
        out = agent.process(sample)
        print({k: v for k, v in out.items() if k not in {"probabilities_tensor", "_model_instance"}})
