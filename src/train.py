"""
Train a lightweight YOLOv8-Nano finger-counting model on CPU.

Usage:
    uv run python src/train.py
    uv run python src/train.py --epochs 20 --imgsz 320 --batch 4
    uv run python src/train.py --data data/finger_counting_v4/data.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import kagglehub
from ultralytics import YOLO

from utils import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    IMG_SIZE,
    MODEL_NAME,
    MODELS_DIR,
    WORKERS,
    prepare_yolo_dataset,
)

DATASET_SLUG = "abdullahmujahidali/hand-gesture-recongition-yolo-v3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8n finger counter on CPU"
    )

    parser.add_argument(
        "--dataset",
        default=DATASET_SLUG,
        help="KaggleHub dataset slug",
    )

    parser.add_argument(
        "--data",
        default=None,
        help="Path to an existing YOLO data.yaml file",
    )

    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help="Base YOLO model/weights",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMG_SIZE,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=WORKERS,
    )

    parser.add_argument(
        "--name",
        default="finger_counting",
        help="Run name under models/",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # لو المستخدم حدد data.yaml نستخدمه مباشرة
    if args.data:
        data_yaml = Path(args.data)

        if not data_yaml.exists():
            raise FileNotFoundError(
                f"Dataset YAML not found: {data_yaml}"
            )

        print(f"Using existing dataset: {data_yaml.resolve()}")

    else:
        # الطريقة القديمة: تنزيل وتجهيز الداتا
        print(
            f"Downloading dataset '{args.dataset}' via kagglehub ..."
        )

        dataset_path = kagglehub.dataset_download(args.dataset)

        print(f"Dataset available at: {dataset_path}")

        data_yaml = prepare_yolo_dataset(dataset_path)

    print(f"Loading base model: {args.model}")

    model = YOLO(args.model)

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=DEVICE,
        project=str(MODELS_DIR),
        name=args.name,
        exist_ok=True,
        patience=10,
        cache=False,
        plots=True,
    )

    best_weights = MODELS_DIR / args.name / "weights" / "best.pt"

    print(f"\nTraining complete. Best weights: {best_weights}")


if __name__ == "__main__":
    main()