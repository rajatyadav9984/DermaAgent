"""
DermaAgent - Standalone Image Inference Script
Runs ResNet18 prediction, confidence calibration, entropy uncertainty scoring,
multi-agent orchestration, and Grad-CAM lookup for a skin lesion image.
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from uncertainty import (
    calculate_confidence,
    calculate_entropy,
    normalize_entropy,
    get_uncertainty_level,
)
from agents.orchestrator import DermaOrchestrator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRIMARY_MODEL_PATH = PROJECT_ROOT / "model" / "skin_model.pth"
FALLBACK_MODEL_PATH = PROJECT_ROOT / "model" / "real_skin_disease_model.pth"
TEST_DIR = PROJECT_ROOT / "dataset_real" / "test"
GRADCAM_DIR = PROJECT_ROOT / "model" / "gradcam"

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_SIZE = 224

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def create_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def load_model():
    model_path = PRIMARY_MODEL_PATH if PRIMARY_MODEL_PATH.exists() else FALLBACK_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = create_model()
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    return model


def find_gradcam(image_path):
    image_name = Path(image_path).stem
    matching = list(GRADCAM_DIR.glob(f"gradcam_*_{image_name}.jpg"))
    return matching[0] if matching else None


def predict(image_path):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image_tensor = image_transform(image).unsqueeze(0).to(DEVICE)
    model = load_model()

    with torch.no_grad():
        logits = model(image_tensor)
        confidence_tensor, predicted_class_tensor, probabilities = calculate_confidence(logits)

    predicted_disease = CLASS_NAMES[predicted_class_tensor.item()]
    confidence = confidence_tensor.item() * 100

    entropy = calculate_entropy(probabilities)
    normalized_entropy = normalize_entropy(entropy, num_classes=len(CLASS_NAMES))
    uncertainty_level = get_uncertainty_level(normalized_entropy.item())

    top_probabilities, top_indices = torch.topk(probabilities, k=3, dim=1)
    top3 = [
        {"class": CLASS_NAMES[idx.item()], "confidence": round(prob.item() * 100, 2)}
        for prob, idx in zip(top_probabilities[0], top_indices[0])
    ]

    prediction_result = {
        "disease": predicted_disease,
        "confidence": round(confidence, 2),
        "top3": top3,
    }
    uncertainty_result = {
        "entropy": round(entropy.item(), 4),
        "normalized_score": round(normalized_entropy.item(), 4),
        "uncertainty_level": uncertainty_level,
    }

    gradcam_path = find_gradcam(image_path) or (GRADCAM_DIR / f"gradcam_{image_path.stem}.jpg")
    orchestrator = DermaOrchestrator()
    agent_response = orchestrator.run(prediction_result, uncertainty_result, str(gradcam_path))
    agent_response["image_path"] = str(image_path)
    return agent_response


if __name__ == "__main__":
    image_files = list(TEST_DIR.rglob("*.jpg"))
    if not image_files:
        raise FileNotFoundError(f"No test images found in {TEST_DIR}")

    test_image = image_files[0]
    print(f"[INFO] Running inference on: {test_image}")
    result = predict(test_image)
    print(f"Predicted Disease : {result['prediction']['disease']}")
    print(f"Confidence        : {result['prediction']['confidence']}%")
    print(f"Uncertainty Level : {result['reliability']['uncertainty_level']}")
    print(f"RAG Sources       : {result['explainability']['rag_sources']}")
    print("[SUCCESS] Inference completed.")
