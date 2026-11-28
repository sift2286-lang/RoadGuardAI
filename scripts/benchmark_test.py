from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import PotholeDetector

TEST_IMAGES = PROJECT_ROOT / "data" / "yolo" / "images" / "test"
TEST_LABELS = PROJECT_ROOT / "data" / "yolo" / "labels" / "test"
MODEL = PROJECT_ROOT / "models" / "pothole_best.pt"


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def ground_truth(image_path):
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]
    boxes = []
    label_path = TEST_LABELS / f"{image_path.stem}.txt"

    if not label_path.exists():
        return boxes

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _, cx, cy, box_width, box_height = map(float, parts)
        x1 = int((cx - box_width / 2) * width)
        y1 = int((cy - box_height / 2) * height)
        x2 = int((cx + box_width / 2) * width)
        y2 = int((cy + box_height / 2) * height)
        boxes.append((x1, y1, x2, y2))

    return boxes


def benchmark(confidence, model_path=None):
    detector = PotholeDetector(model_path or MODEL, confidence=confidence, iou=0.45)
    true_positive = 0
    false_positive = 0
    ground_truth_count = 0

    image_paths = sorted(TEST_IMAGES.glob("*.jpg"))
    limit = getattr(benchmark, "limit", None)
    if limit:
        image_paths = image_paths[:limit]

    for image_path in image_paths:
        truth = ground_truth(image_path)
        ground_truth_count += len(truth)

        image = cv2.imread(str(image_path))
        _, predictions = detector.predict(image)

        matched_truth = set()
        for prediction in predictions:
            predicted_box = (
                prediction["xmin"], prediction["ymin"],
                prediction["xmax"], prediction["ymax"],
            )

            best_match = -1
            best_iou = 0.0
            for index, expected in enumerate(truth):
                if index in matched_truth:
                    continue
                score = iou(predicted_box, expected)
                if score > best_iou:
                    best_iou = score
                    best_match = index

            if best_iou >= 0.5:
                true_positive += 1
                matched_truth.add(best_match)
            else:
                false_positive += 1

    recall = true_positive / ground_truth_count if ground_truth_count else 0.0
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"confidence={confidence:.2f} recall={recall:.3f} precision={precision:.3f} f1={f1:.3f}")


if __name__ == "__main__":
    if not MODEL.exists():
        raise RuntimeError("Train or copy the pothole model first.")

    for threshold in (0.15, 0.25, 0.35, 0.45):
        benchmark(threshold)
