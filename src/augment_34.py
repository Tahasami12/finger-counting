from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_ROOT / "data" / "finger_counting" / "images" / "train"
LABEL_DIR = PROJECT_ROOT / "data" / "finger_counting" / "labels" / "train"

# حسب ترتيب الـ classes:
# 0 = one
# 1 = two
# 2 = three
# 3 = four
# 4 = five
#
# هنزود فقط: 1 و 2 و 5
TARGET_CLASSES = {0, 1, 4}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def has_target_class(label_path: Path) -> bool:
    """يتأكد أن الصورة تحتوي على Class مطلوب."""
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()

        if parts and int(parts[0]) in TARGET_CLASSES:
            return True

    return False


def flip_labels_horizontally(text: str) -> str:
    """تعديل إحداثيات الـ labels عند قلب الصورة أفقيًا."""
    new_lines = []

    for line in text.splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        cls, x, y, w, h = parts

        # عند Horizontal Flip:
        # x الجديد = 1 - x
        new_x = 1 - float(x)

        new_lines.append(
            f"{cls} {new_x:.6f} {float(y):.6f} "
            f"{float(w):.6f} {float(h):.6f}"
        )

    return "\n".join(new_lines) + "\n"


def main():
    created = 0

    for image_path in IMAGE_DIR.iterdir():

        # تجاهل الصور الناتجة من Augmentation سابق
        if "_aug_" in image_path.stem:
            continue

        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        # نشتغل فقط على صور 1 و2 و5
        if not has_target_class(label_path):
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        label_text = label_path.read_text(encoding="utf-8")

        # =========================
        # 1. Horizontal Flip
        # =========================
        flipped = cv2.flip(image, 1)

        flip_name = f"{image_path.stem}_aug_flip"

        cv2.imwrite(
            str(IMAGE_DIR / f"{flip_name}{image_path.suffix}"),
            flipped,
        )

        (LABEL_DIR / f"{flip_name}.txt").write_text(
            flip_labels_horizontally(label_text),
            encoding="utf-8",
        )

        # =========================
        # 2. زيادة بسيطة في الإضاءة
        # =========================
        bright = cv2.convertScaleAbs(
            image,
            alpha=1.2,
            beta=15,
        )

        bright_name = f"{image_path.stem}_aug_bright"

        cv2.imwrite(
            str(IMAGE_DIR / f"{bright_name}{image_path.suffix}"),
            bright,
        )

        (LABEL_DIR / f"{bright_name}.txt").write_text(
            label_text,
            encoding="utf-8",
        )

        # =========================
        # 3. Blur بسيط
        # =========================
        blurred = cv2.GaussianBlur(
            image,
            (5, 5),
            0,
        )

        blur_name = f"{image_path.stem}_aug_blur"

        cv2.imwrite(
            str(IMAGE_DIR / f"{blur_name}{image_path.suffix}"),
            blurred,
        )

        (LABEL_DIR / f"{blur_name}.txt").write_text(
            label_text,
            encoding="utf-8",
        )

        created += 3

    print("=" * 45)
    print(f"Created {created} augmented images for:")
    print("Class 0 = one")
    print("Class 1 = two")
    print("Class 4 = five")
    print("=" * 45)


if __name__ == "__main__":
    main()