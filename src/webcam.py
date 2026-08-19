"""
Live webcam finger counting.

Press 'q' to quit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from utils import DEVICE, IMG_SIZE, MODELS_DIR, top_finger_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live webcam finger counting"
    )

    parser.add_argument(
        "--weights",
        default=str(
            MODELS_DIR / "finger_counting" / "weights" / "best.pt"
        ),
        help="Path to trained YOLO weights",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam index",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMG_SIZE,
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)

    # التأكد من وجود الموديل
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found at {weights_path}. "
            "Train the model first with src/train.py."
        )

    # تحميل الموديل
    model = YOLO(str(weights_path))

    # فتح الكاميرا
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {args.camera}"
        )

    print("Webcam started. Press 'q' to quit.")
    print("Showing predictions in the terminal...")

    try:
        while True:
            # قراءة Frame من الكاميرا
            ok, frame = cap.read()

            if not ok:
                print("Failed to read frame from webcam.")
                break

            # تشغيل الموديل
            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=DEVICE,
                verbose=False,
            )

            result = results[0]

            # اختيار أعلى Prediction
            count = top_finger_count(result)

            # طباعة كل Predictions في الـ Terminal
            if result.boxes is not None and len(result.boxes) > 0:
                for cls_id, conf in zip(
                    result.boxes.cls,
                    result.boxes.conf
                ):
                    cls_id = int(cls_id.item())
                    confidence = float(conf.item())

                    print(
                        f"Prediction: {result.names[cls_id]} | "
                        f"Confidence: {confidence:.2f}"
                    )

            # رسم الـ Bounding Boxes
            annotated = result.plot()

            # عرض أعلى Prediction مباشرة
            label = (
                f"Fingers: {count}"
                if count is not None
                else "Fingers: -"
            )

            cv2.putText(
                annotated,
                label,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )

            # عرض الكاميرا
            cv2.imshow(
                "Finger Counting - Webcam (press q to quit)",
                annotated,
            )

            # الخروج عند الضغط على q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()