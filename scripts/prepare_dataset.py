import random
import shutil
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
YOLO_DIR = PROJECT_ROOT / "data" / "yolo"


def find_dataset_pairs():
    pairs = []
    for image in RAW_DIR.rglob("*.jpg"):
        label = image.with_suffix(".txt")
        if label.exists():
            pairs.append((image, label))
    return sorted(pairs)


def copy_split(pairs, split):
    image_dir = YOLO_DIR / "images" / split
    label_dir = YOLO_DIR / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for image, label in pairs:
        shutil.copy2(image, image_dir / image.name)
        shutil.copy2(label, label_dir / label.name)


def main(seed=42, train_ratio=0.8, val_ratio=0.1):
    pairs = find_dataset_pairs()
    if not pairs:
        raise RuntimeError("No JPG/TXT pairs found. Run scripts/download_dataset.py first.")

    random.Random(seed).shuffle(pairs)
    train_count = int(len(pairs) * train_ratio)
    val_count = int(len(pairs) * val_ratio)

    train_pairs = pairs[:train_count]
    val_pairs = pairs[train_count:train_count + val_count]
    test_pairs = pairs[train_count + val_count:]

    for split_dir in (YOLO_DIR / "images", YOLO_DIR / "labels"):
        if split_dir.exists():
            shutil.rmtree(split_dir)

    copy_split(train_pairs, "train")
    copy_split(val_pairs, "val")
    copy_split(test_pairs, "test")

    yaml_path = PROJECT_ROOT / "pothole.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(YOLO_DIR).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "pothole"},
    }, sort_keys=False), encoding="utf-8")

    print(f"Prepared {len(train_pairs)} training, {len(val_pairs)} validation, and {len(test_pairs)} test images.")
    print(f"Dataset configuration: {yaml_path}")


if __name__ == "__main__":
    main()
