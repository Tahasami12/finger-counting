"""
Shared utilities for the finger-counting project.

Contains:
- Lightweight CPU-friendly training config
- Robust dataset discovery (Kaggle datasets are not always laid out the
  same way, so we scan the downloaded folder instead of assuming a fixed
  structure)
- Conversion of a "flat" Darknet/YOLO-style dataset (images + .txt label
  files sitting next to each other, with an optional classes.txt /
  obj.names file) into the folder layout Ultralytics YOLO expects:

    data/finger_counting/
        images/train/*.jpg
        images/val/*.jpg
        labels/train/*.txt
        labels/val/*.txt
        data.yaml
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import yaml

# --------------------------------------------------------------------------
# CPU / low-RAM friendly training configuration
# --------------------------------------------------------------------------
MODEL_NAME = "yolov8n.pt"      # Nano model: smallest/fastest YOLOv8 variant
IMG_SIZE = 416                  # 320 also works if you need it even lighter
BATCH_SIZE = 8
EPOCHS = 30
WORKERS = 0                     # 0 avoids multiprocessing overhead (Windows-safe)
DEVICE = "cpu"
DEFAULT_CLASSES = ["1", "2", "3", "4", "5"]  # fallback if no classes file found

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES_FILENAMES = {"classes.txt", "obj.names"}
IGNORE_TXT_FILENAMES = {"train.txt", "test.txt", "val.txt", "valid.txt", "obj.data"}


def _find_classes_file(root: Path) -> Path | None:
    for p in root.rglob("*"):
        if p.is_file() and p.name.lower() in CLASSES_FILENAMES:
            return p
    return None


def _read_classes(root: Path) -> list[str]:
    classes_file = _find_classes_file(root)
    if classes_file is not None:
        names = [
            line.strip()
            for line in classes_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if names:
            print(f"Found classes file: {classes_file} -> {names}")
            return names
    print(f"No classes.txt/obj.names found. Assuming default classes: {DEFAULT_CLASSES}")
    return list(DEFAULT_CLASSES)


def find_image_label_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Recursively scan `root` and pair up images with same-stem .txt labels."""
    images_by_stem: dict[str, Path] = {}
    labels_by_stem: dict[str, Path] = {}

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in IMAGE_EXTS:
            images_by_stem.setdefault(p.stem, p)
        elif suffix == ".txt" and p.name.lower() not in IGNORE_TXT_FILENAMES and p.name.lower() not in CLASSES_FILENAMES:
            labels_by_stem.setdefault(p.stem, p)

    pairs = []
    for stem, img_path in images_by_stem.items():
        lbl_path = labels_by_stem.get(stem)
        if lbl_path is not None:
            pairs.append((img_path, lbl_path))

    return pairs


def prepare_yolo_dataset(
    raw_dataset_path: str | Path,
    output_dir: str | Path = DATA_DIR / "finger_counting",
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Path:
    """
    Scan a raw KaggleHub-downloaded dataset, split it into train/val, copy
    files into the Ultralytics-expected layout, and write data.yaml.

    Returns the path to the generated data.yaml.
    """
    raw_dataset_path = Path(raw_dataset_path)
    output_dir = Path(output_dir)

    data_yaml_path = output_dir / "data.yaml"
    if data_yaml_path.exists():
        print(f"Dataset already prepared at {output_dir}, skipping conversion.")
        return data_yaml_path

    classes = _read_classes(raw_dataset_path)
    pairs = find_image_label_pairs(raw_dataset_path)

    if not pairs:
        raise RuntimeError(
            f"No matching image/label (.txt) pairs found under {raw_dataset_path}. "
            "Inspect the folder structure manually and adjust find_image_label_pairs()."
        )

    print(f"Found {len(pairs)} labeled image/label pairs.")

    random.seed(seed)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    for split, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        img_out = output_dir / "images" / split
        lbl_out = output_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        used_names: set[str] = set()
        for img_path, lbl_path in split_pairs:
            name = img_path.stem
            # Avoid filename collisions across nested subfolders
            if name in used_names:
                name = f"{img_path.parent.name}_{name}"
            used_names.add(name)

            shutil.copy2(img_path, img_out / f"{name}{img_path.suffix.lower()}")
            shutil.copy2(lbl_path, lbl_out / f"{name}.txt")

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(classes)},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"Train images: {len(train_pairs)} | Val images: {len(val_pairs)}")
    print(f"Wrote {data_yaml_path}")
    return data_yaml_path


def top_finger_count(result) -> int | None:
    """
    Given a single Ultralytics `Results` object, return the finger count
    (class name, as an int) of the highest-confidence detection, or None
    if nothing was detected.
    """
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    best_idx = int(boxes.conf.argmax())
    cls_id = int(boxes.cls[best_idx].item())
    class_name = result.names[cls_id]
    try:
        return int(class_name)
    except ValueError:
        return None
