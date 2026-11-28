from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "pothole_best.pt"


class PotholeDetector:
    def __init__(self, model_path=None, confidence=0.25, iou=0.45):
        self.model_path = Path(model_path or DEFAULT_MODEL)
        self.confidence = confidence
        self.iou = iou
        self.model = None

        if self.model_path.exists():
            self.model = YOLO(str(self.model_path))

    @property
    def is_ready(self):
        return self.model is not None

    def predict(self, frame):
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy image array")

        if not self.is_ready:
            raise RuntimeError("Pothole model is missing. Train the model first.")

        height, width = frame.shape[:2]
        detections = self._predict_one(frame)

        # Tiled inference catches potholes that become too small in a distant full-frame view.
        if width >= 900 or height >= 700:
            tile_width = min(640, width)
            tile_height = min(640, height)
            overlap_x = int(tile_width * 0.20)
            overlap_y = int(tile_height * 0.20)

            x_starts = list(range(0, max(1, width - tile_width + 1), max(1, tile_width - overlap_x)))
            y_starts = list(range(0, max(1, height - tile_height + 1), max(1, tile_height - overlap_y)))

            if x_starts[-1] != width - tile_width:
                x_starts.append(width - tile_width)
            if y_starts[-1] != height - tile_height:
                y_starts.append(height - tile_height)

            for y0 in y_starts:
                for x0 in x_starts:
                    tile = frame[y0:y0 + tile_height, x0:x0 + tile_width]
                    tile_detections = self._predict_one(tile)

                    for detection in tile_detections:
                        detection["xmin"] += x0
                        detection["xmax"] += x0
                        detection["ymin"] += y0
                        detection["ymax"] += y0
                        detection["area"] = (
                            max(0, detection["xmax"] - detection["xmin"])
                            * max(0, detection["ymax"] - detection["ymin"])
                        )
                        detections.append(detection)

        detections = self._deduplicate(detections)

        # Recover candidates missed by YOLO, especially in low resolution or unusual lighting.
        fallback_detections = self._cv_fallback(frame)
        detections.extend(fallback_detections)
        detections = self._deduplicate(detections)

        annotated = frame.copy()
        for detection in detections:
            x1, y1, x2, y2 = detection["xmin"], detection["ymin"], detection["xmax"], detection["ymax"]
            label = detection["label"]
            confidence = detection["confidence"]

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 210, 255), 3)
            text = f"{label}: {confidence:.1%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), (0, 210, 255), -1)
            cv2.putText(annotated, text, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)

        cv2.putText(
            annotated,
            f"Potholes detected: {len(detections)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 210, 255),
            3,
            cv2.LINE_AA,
        )

        return annotated, detections

    def _box_iou(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union else 0.0

    def _deduplicate(self, detections):
        detections = sorted(detections, key=lambda item: item["confidence"], reverse=True)
        kept = []

        for candidate in detections:
            candidate_box = (
                candidate["xmin"], candidate["ymin"],
                candidate["xmax"], candidate["ymax"],
            )

            duplicate = False
            for existing in kept:
                existing_box = (
                    existing["xmin"], existing["ymin"],
                    existing["xmax"], existing["ymax"],
                )
                if self._box_iou(candidate_box, existing_box) >= 0.55:
                    duplicate = True
                    break

            if not duplicate:
                kept.append(candidate)

        return kept

    def _predict_one(self, image):
        result = self.model.predict(
            image,
            conf=self.confidence,
            iou=self.iou,
            imgsz=640,
            augment=False,
            verbose=False,
        )[0]

        detections = []
        boxes = result.boxes
        if boxes is None:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            cls_id = int(box.cls[0])

            detections.append({
                "label": result.names.get(cls_id, "pothole"),
                "confidence": confidence,
                "xmin": x1,
                "ymin": y1,
                "xmax": x2,
                "ymax": y2,
                "area": max(0, x2 - x1) * max(0, y2 - y1),
            })

        return detections

    def _cv_fallback(self, frame):
        height, width = frame.shape[:2]
        road_roi = frame[int(height * 0.40):height, :]
        gray = cv2.cvtColor(road_roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        mask = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            7,
        )

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        image_area = width * height

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < max(700, image_area * 0.0008):
                continue
            if area > image_area * 0.12:
                continue

            x, y, box_width, box_height = cv2.boundingRect(contour)
            y += int(height * 0.40)

            if box_width < 25 or box_height < 15:
                continue

            aspect_ratio = box_width / max(box_height, 1)
            if aspect_ratio < 0.35 or aspect_ratio > 5.0:
                continue

            extent = area / max(box_width * box_height, 1)
            if extent < 0.20:
                continue

            candidates.append({
                "label": "pothole-fallback",
                "confidence": 0.35,
                "xmin": int(x),
                "ymin": int(y),
                "xmax": int(x + box_width),
                "ymax": int(y + box_height),
                "area": int(area),
            })

        return candidates
