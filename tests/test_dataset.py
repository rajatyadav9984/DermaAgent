"""
DermaAgent - HAM10000 Dataset Validation & Split Integrity Tests
Validates HAM10000 raw files, 7-class taxonomy, 0-leakage lesion-level splits,
class weights, and expandable registry consistency.
"""

import json
from pathlib import Path
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HAM_DIR = PROJECT_ROOT / "data_raw" / "HAM10000"
SPLIT_DIR = PROJECT_ROOT / "dataset_real"
HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def test_ham10000_raw_files_exist():
    """Verify presence of HAM10000 metadata and image folders."""
    meta_csv = HAM_DIR / "HAM10000_metadata.csv"
    part1 = HAM_DIR / "HAM10000_images_part_1"
    part2 = HAM_DIR / "HAM10000_images_part_2"

    assert meta_csv.exists(), "HAM10000_metadata.csv missing"
    assert part1.exists() and part2.exists(), "HAM10000 image folders missing"

    df = pd.read_csv(meta_csv)
    assert len(df) == 10015, f"Expected 10015 rows, got {len(df)}"
    assert sorted(df["dx"].unique().tolist()) == sorted(HAM_CLASSES)


def test_ham10000_zero_leakage_splits():
    """Verify 0 image overlap and 0 lesion_id leakage across train, val, and test splits."""
    meta_csv = HAM_DIR / "HAM10000_metadata.csv"
    df = pd.read_csv(meta_csv)
    img_to_lesion = dict(zip(df["image_id"], df["lesion_id"]))

    img_splits = {}
    lesion_splits = {}
    for split_name in ["train", "val", "test"]:
        split_path = SPLIT_DIR / split_name
        assert split_path.exists(), f"Missing split {split_name}"
        classes_present = sorted([d.name for d in split_path.iterdir() if d.is_dir()])
        assert classes_present == HAM_CLASSES
        ids = {p.stem for p in split_path.rglob("*.jpg")}
        assert len(ids) > 0
        img_splits[split_name] = ids
        lesion_splits[split_name] = {img_to_lesion.get(i) for i in ids}

    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert len(img_splits[s1] & img_splits[s2]) == 0, f"Image overlap between {s1} and {s2}"
        assert len(lesion_splits[s1] & lesion_splits[s2]) == 0, f"Lesion leakage between {s1} and {s2}"


def test_ham10000_model_and_weights_exist():
    """Verify HAM10000 checkpoint, class weights, and registry alignment."""
    weights_path = PROJECT_ROOT / "model" / "class_weights.pt"
    model_path = PROJECT_ROOT / "model" / "skin_model.pth"
    registry_path = PROJECT_ROOT / "configs" / "registry.json"

    assert weights_path.exists(), "class_weights.pt missing"
    assert model_path.exists(), "skin_model.pth missing"
    assert registry_path.exists(), "configs/registry.json missing"

    w_data = torch.load(weights_path, weights_only=False)
    assert w_data["classes"] == HAM_CLASSES
    assert len(w_data["weights"]) == 7

    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    assert sorted(reg["disease_registry"].keys()) == sorted(HAM_CLASSES)
