import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from src.detector import PotholeDetector


class PotholeVideoProcessor(VideoProcessorBase):
    def __init__(self, confidence=0.35, iou=0.45):
        self.detector = PotholeDetector(confidence=confidence, iou=iou)
        self.latest_detections = []

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        if self.detector.is_ready:
            try:
                annotated, detections = self.detector.predict(image)
                self.latest_detections = detections
            except Exception:
                annotated = image
        else:
            annotated = image

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")
