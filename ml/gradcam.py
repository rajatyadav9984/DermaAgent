"""
DermaAgent - Grad-CAM Visual Explainability
Generates class-activation heatmaps overlaid on the original skin lesion image.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
PRIMARY_MODEL_PATH = BASE_DIR / "model" / "skin_model.pth"
FALLBACK_MODEL_PATH = BASE_DIR / "model" / "real_skin_disease_model.pth"
TEST_DIR = BASE_DIR / "dataset_real" / "test"
OUTPUT_DIR = BASE_DIR / "model" / "gradcam"

IMAGE_SIZE = 224
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_default_model = None
activations = None
gradients = None


def _get_default_model():
    global _default_model
    if _default_model is not None:
        return _default_model

    model_path = PRIMARY_MODEL_PATH if PRIMARY_MODEL_PATH.exists() else FALLBACK_MODEL_PATH
    loaded = models.resnet18(weights=None)
    loaded.fc = nn.Linear(loaded.fc.in_features, len(CLASS_NAMES))

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    loaded.load_state_dict(checkpoint)
    loaded = loaded.to(DEVICE)
    loaded.eval()
    _default_model = loaded
    return _default_model


def forward_hook(module, inputs, output):
    global activations
    activations = output


def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]


def generate_gradcam(image_path, model_instance=None, class_names=None):
    """Generate and save a Grad-CAM overlay image for the predicted class."""
    global activations, gradients
    activations = None
    gradients = None

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    active_model = model_instance if model_instance is not None else _get_default_model()
    active_classes = class_names if class_names is not None else CLASS_NAMES

    target_layer = active_model.layer4[-1]
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        original_image = Image.open(image_path).convert("RGB")
        input_tensor = transform(original_image).unsqueeze(0).to(DEVICE)

        active_model.zero_grad()
        output = active_model(input_tensor)

        probabilities = F.softmax(output, dim=1)
        _, predicted_class = torch.max(probabilities, dim=1)
        predicted_index = predicted_class.item()
        predicted_name = active_classes[predicted_index]

        score = output[0, predicted_index]
        score.backward()

        if gradients is None or activations is None:
            raise RuntimeError("Gradients or activations were not captured.")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1)
        cam = F.relu(cam).squeeze().detach().cpu().numpy()

        cam -= cam.min()
        if cam.max() != 0:
            cam /= cam.max()

        cam_image = Image.fromarray(np.uint8(cam * 255)).resize(original_image.size)
        cam_array = np.array(cam_image) / 255.0

        fig = plt.figure(figsize=(8, 8))
        plt.imshow(original_image)
        plt.imshow(cam_array, cmap="jet", alpha=0.45)
        plt.axis("off")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / f"gradcam_{predicted_name}_{image_path.stem}.jpg"
        plt.savefig(output_path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

        return output_path
    finally:
        forward_handle.remove()
        backward_handle.remove()


if __name__ == "__main__":
    print(f"[INFO] Device: {DEVICE}")
    image_files = list(TEST_DIR.rglob("*.jpg"))
    if image_files:
        output = generate_gradcam(image_files[0])
        print(f"[SUCCESS] Grad-CAM saved to: {output}")
    else:
        print("[WARNING] No test images found in dataset_real/test.")
