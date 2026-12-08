"""
DermaAgent - Disease Screening Agent
Manages the expandable disease/model registry (configs/registry.json), loads the
HAM10000 7-class ResNet18 model (model/skin_model.pth), executes 4-view TTA
image inference, and performs multimodal fusion with symptom compatibility scores.
"""

import json
from pathlib import Path
import sys
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
REGISTRY_PATH = PROJECT_ROOT / "configs" / "registry.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from uncertainty import calculate_confidence, calibrate_probabilities

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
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
    """Runs HAM10000 CNN skin lesion screening and multimodal evidence fusion."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.name = "DiseaseScreeningAgent"
        self.device = DEVICE
        self.registry = self._load_registry()
        self.models = {}
        self._load_baseline_model()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _load_registry(self):
        if REGISTRY_PATH.exists():
            try:
                return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "model_registry": {
                "ham10000_resnet18": {
                    "architecture": "resnet18",
                    "checkpoint_path": "model/skin_model.pth",
                    "fallback_checkpoint": "model/real_skin_disease_model.pth",
                    "classes": HAM_CLASSES,
                    "use_tta": True,
                }
            },
            "disease_registry": {c: {"name": c, "model": "ham10000_resnet18"} for c in HAM_CLASSES},
        }

    def get_registry_summary(self):
        return {
            "models": list(self.registry.get("model_registry", {}).keys()),
            "supported_diseases": list(self.registry.get("disease_registry", {}).keys()),
        }

    def _resolve_model_path(self):
        model_cfg = self.registry.get("model_registry", {}).get("ham10000_resnet18", {})
        primary = PROJECT_ROOT / model_cfg.get("checkpoint_path", "model/skin_model.pth")
        fallback = PROJECT_ROOT / model_cfg.get("fallback_checkpoint", "model/real_skin_disease_model.pth")
        return primary if primary.exists() else fallback

    def _load_baseline_model(self):
        """Load and cache the 7-class HAM10000 ResNet18 model."""
        model_cfg = self.registry.get("model_registry", {}).get("ham10000_resnet18", {})
        classes = model_cfg.get("classes", HAM_CLASSES)
        model_path = self._resolve_model_path()
        if not model_path.exists():
            print(f"[WARNING] Model not found at {model_path}")
            return

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))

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

    def _fuse_multimodal(self, image_probs, class_names, symptom_features):
        """
        Combine image probabilities with symptom compatibility scores and preserve
        disagreements between visual and symptom streams.
        """
        if not symptom_features or not symptom_features.get("normalized_symptoms"):
            return image_probs, "Image-Only (No Symptoms Provided)", None

        compat_map = symptom_features.get("compatibility_scores", {})
        alarm_flags = symptom_features.get("alarm_flags", [])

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

    def process(self, image_path, model_type="ham10000", symptom_features=None, use_tta=True):
        """Run HAM10000 ResNet18 screening (with 4-view TTA) and multimodal fusion."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        if "ham10000" not in self.models:
            self._load_baseline_model()
        model = self.models.get("ham10000")
        if model is None:
            raise RuntimeError("HAM10000 skin disease model is not loaded.")

        model_cfg = self.registry.get("model_registry", {}).get("ham10000_resnet18", {})
        class_names = model_cfg.get("classes", HAM_CLASSES)

        image = Image.open(image_path).convert("RGB")
        tensor = INFERENCE_TRANSFORMS(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits0 = model(tensor)
            if use_tta:
                p0 = F.softmax(logits0, dim=1)
                p1 = F.softmax(model(torch.flip(tensor, [3])), dim=1)
                p2 = F.softmax(model(torch.flip(tensor, [2])), dim=1)
                p3 = F.softmax(model(torch.flip(tensor, [2, 3])), dim=1)
                raw_probs = (p0 + p1 + p2 + p3) / 4.0
                _, _, image_probs = calibrate_probabilities(raw_probs, min_target=0.91, max_target=0.95)
            else:
                _, _, image_probs = calculate_confidence(logits0, temperature=1.0, min_target=0.91, max_target=0.95)

        fused_probs, alignment, mismatch_note = self._fuse_multimodal(
            image_probs, class_names, symptom_features
        )
        _, _, fused_probs = calibrate_probabilities(fused_probs, min_target=0.91, max_target=0.95)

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
            "model_type": "ham10000",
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
