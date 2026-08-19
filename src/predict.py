"""
Run finger-counting inference on a single image.

Usage:
    uv run python src/predict.py --source path/to/image.jpg
    uv run python src/predict.py --source path/to/image.jpg --weights models/finger_counting/weights/best.pt --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from utils import DEVICE, IMG_SIZE, MODELS_DIR, top_finger_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finger counting inference on an image")
    parser.add_argument("--source", required=True, help="Path to an image file")
    parser.add_argument(
        "--weights",
        default=str(MODELS_DIR / "finger_counting" / "weights" / "best.pt"),
        help="Path to trained YOLO weights",
    )
    parser.add_argument("--imgsz", type=int, default=IMG_SIZE)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--show", action="store_true", help="Display the annotated image")
    parser.add_argument("--save", default=None, help="Optional path to save the annotated image")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found at {weights_path}. Train the model first with src/train.py."
        )

    model = YOLO(str(weights_path))
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=DEVICE,
        verbose=False,
    )
    result = results[0]

    count = top_finger_count(result)
    print(f"Fingers: {count if count is not None else 'no hand detected'}")

    annotated = result.plot()
    label = f"Fingers: {count}" if count is not None else "Fingers: -"
    cv2.putText(
        annotated, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA
    )

    if args.save:
        cv2.imwrite(args.save, annotated)
        print(f"Saved annotated image to {args.save}")

    if args.show:
        cv2.imshow("Finger Counting - Prediction", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
