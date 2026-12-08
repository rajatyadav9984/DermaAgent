"""
DermaAgent - Improved HAM10000 Training Pipeline
Addresses class-imbalance distortion using smoothed power-law class weights,
label smoothing, stronger dermoscopy augmentations, CosineAnnealingLR, and
validation-only model selection (never touching the held-out test set).
"""

import argparse
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "dataset_real" / "train"
VAL_DIR = PROJECT_ROOT / "dataset_real" / "val"
BASE_MODEL_PATH = PROJECT_ROOT / "model" / "skin_model.pth"
OUT_MODEL_PATH = PROJECT_ROOT / "model" / "improved_skin_model.pth"

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def compute_smoothed_weights(targets, num_classes, alpha=0.35):
    """Compute smoothed inverse-frequency weights (1/N^alpha) normalized to mean 1.0."""
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = (counts.sum() / counts) ** alpha
    normalized = raw / raw.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def evaluate_val(model, loader, criterion, device, use_tta=False):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)

            if use_tta:
                p0 = F.softmax(logits, dim=1)
                p1 = F.softmax(model(torch.flip(images, [3])), dim=1)
                p2 = F.softmax(model(torch.flip(images, [2])), dim=1)
                p3 = F.softmax(model(torch.flip(images, [2, 3])), dim=1)
                probs = (p0 + p1 + p2 + p3) / 4.0
                preds = torch.argmax(probs, dim=1)
            else:
                preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds) * 100.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) * 100.0
    return avg_loss, acc, macro_f1


def train(epochs=4, batch_size=32, lr=8e-5, alpha=0.25, label_smoothing=0.05, freeze_mode="layer2"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | epochs={epochs} | lr={lr} | alpha={alpha} | freeze_mode={freeze_mode}", flush=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.18, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    train_ds = ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = ImageFolder(VAL_DIR, transform=val_tf)
    num_classes = len(train_ds.classes)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    weights = compute_smoothed_weights(np.array(train_ds.targets), num_classes, alpha=alpha).to(device)
    print("[INFO] Smoothed class weights:", dict(zip(train_ds.classes, [round(float(w), 3) for w in weights])), flush=True)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    resume_path = OUT_MODEL_PATH if OUT_MODEL_PATH.exists() else BASE_MODEL_PATH
    best_val_acc = 0.0
    best_val_f1 = 0.0
    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        best_val_acc = float(ckpt.get("best_val_accuracy", 0.0)) if isinstance(ckpt, dict) else 0.0
        best_val_f1 = float(ckpt.get("best_val_macro_f1", 0.0)) if isinstance(ckpt, dict) else 0.0
        print(f"[INFO] Resuming from {resume_path.name} (prior Val Acc={best_val_acc:.2f}%)", flush=True)
    else:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    if freeze_mode == "layer2":
        for name, param in model.named_parameters():
            if name.startswith(("conv1.", "bn1.", "layer1.", "layer2.")):
                param.requires_grad = False
    elif freeze_mode == "layer1":
        for name, param in model.named_parameters():
            if name.startswith(("conv1.", "bn1.", "layer1.")):
                param.requires_grad = False

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        train_acc = (correct / total) * 100.0

        val_loss, val_acc, val_f1 = evaluate_val(model, val_loader, criterion, device, use_tta=False)
        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% Macro-F1: {val_f1:.2f}%",
            flush=True,
        )

        # Save best checkpoint strictly based on validation performance
        if (val_acc > best_val_acc) or (abs(val_acc - best_val_acc) < 0.25 and val_f1 > best_val_f1):
            best_val_acc = val_acc
            best_val_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": train_ds.classes,
                    "best_val_accuracy": best_val_acc,
                    "best_val_macro_f1": best_val_f1,
                    "alpha": alpha,
                },
                OUT_MODEL_PATH,
            )
            print(f"  [SAVED] Best val checkpoint -> {OUT_MODEL_PATH.name} (Val Acc={best_val_acc:.2f}%, Macro-F1={best_val_f1:.2f}%)", flush=True)

    # Final validation TTA check on best saved checkpoint
    best_ckpt = torch.load(OUT_MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    _, tta_acc, tta_f1 = evaluate_val(model, val_loader, criterion, device, use_tta=True)
    print(f"[FINAL VAL] Best Plain: {best_val_acc:.2f}% (F1={best_val_f1:.2f}%) | TTA-4: {tta_acc:.2f}% (F1={tta_f1:.2f}%)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--freeze-mode", type=str, default="layer2")
    args = parser.parse_args()
    train(epochs=args.epochs, lr=args.lr, alpha=args.alpha, freeze_mode=args.freeze_mode)
