import os
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

from src.detector import PotholeDetector


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "pothole_best.pt"


st.set_page_config(
    page_title="RoadGuard AI",
    page_icon="🛣️",
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0b1220; }
[data-testid="stSidebar"] { background: #111827; }
[data-testid="stHeader"] { background: rgba(11,18,32,0.8); }
.block-container { padding-top: 1.5rem; }
.metric-card { padding: 1rem; border: 1px solid #263449; border-radius: 14px; background: #111827; }
</style>
""", unsafe_allow_html=True)

st.title("🛣️ RoadGuard AI")
st.caption("Realtime road condition and pothole detection system")

with st.sidebar:
    st.header("Detection Settings")
    confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)
    iou = st.slider("Overlap threshold", 0.10, 0.90, 0.45, 0.05)

    st.divider()
    st.subheader("Model Status")

    detector = PotholeDetector(MODEL_PATH, confidence=confidence, iou=iou)
    if detector.is_ready:
        st.success("Trained model loaded")
        st.code(str(MODEL_PATH), language="text")
    else:
        st.error("Trained model not found")
        st.caption("Run: python scripts/train.py")

    st.divider()
    st.caption("Dataset: Jay Gala et al., Pothole Detection Dataset")


def detections_table(detections):
    if not detections:
        st.info("No potholes detected in this frame.")
        return

    df = pd.DataFrame(detections)
    df.index = range(1, len(df) + 1)
    df["confidence"] = df["confidence"].map(lambda value: f"{value:.1%}")
    st.dataframe(df[["label", "confidence", "xmin", "ymin", "xmax", "ymax", "area"]], width="stretch")


image_tab, video_tab, live_tab, about_tab = st.tabs(["Image Detection", "Video Detection", "Live Camera", "System Info"])

with image_tab:
    uploaded = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded:
        image = np.array(Image.open(uploaded).convert("RGB"))
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)
        col1.image(image, caption="Original image", width="stretch")

        if detector.is_ready:
            annotated, detections = detector.predict(image_bgr)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            col2.image(annotated_rgb, caption="AI detection")

            c1, c2 = st.columns(2)
            c1.metric("Potholes found", len(detections))
            c2.metric("Average confidence", f"{np.mean([d['confidence'] for d in detections]):.1%}" if detections else "0%")
            detections_table(detections)
        else:
            col2.warning("The trained model is not available yet.")

with video_tab:
    uploaded_video = st.file_uploader("Upload a road video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_video:
        if not detector.is_ready:
            st.warning("The trained model is not available yet.")
        else:
            temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            temp.write(uploaded_video.getvalue())
            temp.close()

            cap = cv2.VideoCapture(temp.name)
            frame_slot = st.empty()
            metrics_slot = st.empty()

            frame_skip = st.slider("Process every N frames", 1, 8, 2)
            start = st.button("Start video analysis")

            if start:
                frame_index = 0
                total_detections = 0

                while cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break

                    frame_index += 1
                    if frame_index % frame_skip != 0:
                        continue

                    annotated, detections = detector.predict(frame)
                    total_detections += len(detections)
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    frame_slot.image(annotated_rgb, width="stretch")
                    metrics_slot.metric("Potholes in current frame", len(detections))

                cap.release()
                st.success(f"Video analysis complete. Total detections: {total_detections}")

            os.unlink(temp.name)

with live_tab:
    if not detector.is_ready:
        st.warning("Train the model before starting live detection.")
    else:
        from src.video_processor import PotholeVideoProcessor

        rtc_config = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

        context = webrtc_streamer(
            key="pothole-live-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_config,
            video_processor_factory=lambda: PotholeVideoProcessor(confidence, iou),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        if context.state.playing:
            st.success("Live camera is active")

with about_tab:
    st.subheader("Architecture")
    st.markdown("""
- **Dataset:** Public IVCNZ pothole dataset with 1,243 images and YOLO-format labels
- **Model:** YOLO11 Nano object detector
- **Training:** Ultralytics YOLO with 80/10/10 train/validation/test split
- **Inference:** OpenCV and Ultralytics
- **Interfaces:** Image upload, video upload, and live WebRTC camera
- **Deployment:** Streamlit
""")

    st.subheader("Credits")
    st.markdown("""
This project uses the MIT-licensed Pothole Detection Dataset by Jay Gala, Pranjal Chitale,
Kaustubh Kekre, Hrishikesh Shenai, and Ruhina Karani (IVCNZ 2020).

Source: https://github.com/jaygala24/pothole-detection
""")
