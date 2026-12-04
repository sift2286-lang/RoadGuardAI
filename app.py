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


VIDEO_RESULT_COLUMNS = ["frame", "label", "confidence", "xmin", "ymin", "xmax", "ymax", "area"]
VIDEO_FRAME_COUNT_COLUMNS = ["frame", "pothole_count"]

if "video_analysis_frame_counts" not in st.session_state:
    st.session_state["video_analysis_frame_counts"] = []


def release_uploaded_video():
    cap = st.session_state.get("video_analysis_capture")
    if cap is not None:
        cap.release()
        st.session_state["video_analysis_capture"] = None

    temp_path = st.session_state.get("video_analysis_temp_path")
    if temp_path is not None:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        st.session_state["video_analysis_temp_path"] = None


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

    if not detector.is_ready:
        st.warning("The trained model is not available yet.")
    else:
        running = st.session_state.get("video_analysis_running", False)
        frame_skip = st.slider(
            "Process every N frames",
            1,
            8,
            1,
            disabled=running,
            key="video-frame-skip",
        )
        start_col, stop_col = st.columns(2)
        start = start_col.button("Start video analysis", disabled=running or uploaded_video is None)
        stop = stop_col.button("Stop video analysis", disabled=not running)

        if st.session_state.get("video_analysis_error"):
            st.error(st.session_state["video_analysis_error"])

        if start:
            temp_path = None
            cap = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp:
                    temp_path = temp.name
                    temp.write(uploaded_video.getvalue())

                cap = cv2.VideoCapture(temp_path)
                if not cap.isOpened():
                    raise RuntimeError("OpenCV could not open the uploaded video.")
            except Exception as error:
                if cap is not None:
                    cap.release()
                if temp_path is not None and os.path.exists(temp_path):
                    os.unlink(temp_path)
                st.session_state["video_analysis_error"] = str(error)
                st.rerun()

            st.session_state["video_analysis_capture"] = cap
            st.session_state["video_analysis_temp_path"] = temp_path
            st.session_state["video_analysis_rows"] = []
            st.session_state["video_analysis_frame_counts"] = []
            st.session_state["video_analysis_frame_index"] = 0
            st.session_state["video_analysis_total_detections"] = 0
            st.session_state["video_analysis_latest_frame"] = None
            st.session_state["video_analysis_latest_count"] = 0
            st.session_state["video_analysis_status"] = "running"
            st.session_state["video_analysis_error"] = None
            st.session_state["video_analysis_running"] = True
            st.rerun()

        if stop:
            st.session_state["video_analysis_running"] = False
            st.session_state["video_analysis_status"] = "stopped"
            release_uploaded_video()
            st.rerun()

        @st.fragment(
            run_every=0.25 if st.session_state.get("video_analysis_running", False) else None,
            key="video-detection",
        )
        def render_video_frames():
            if st.session_state.get("video_analysis_running", False):
                cap = st.session_state["video_analysis_capture"]

                try:
                    for _ in range(frame_skip):
                        ok, frame = cap.read()
                        if not ok:
                            st.session_state["video_analysis_running"] = False
                            st.session_state["video_analysis_status"] = "complete"
                            release_uploaded_video()
                            st.rerun()

                        frame_index = st.session_state["video_analysis_frame_index"] + 1
                        st.session_state["video_analysis_frame_index"] = frame_index
                        if frame_index % frame_skip != 0:
                            continue

                        annotated, detections = detector.predict(frame)
                        st.session_state["video_analysis_total_detections"] += len(detections)
                        st.session_state["video_analysis_frame_counts"].append(
                            {"frame": frame_index, "pothole_count": len(detections)}
                        )
                        st.session_state["video_analysis_rows"].extend(
                            {"frame": frame_index, **detection} for detection in detections
                        )
                        st.session_state["video_analysis_latest_frame"] = cv2.cvtColor(
                            annotated, cv2.COLOR_BGR2RGB
                        )
                        st.session_state["video_analysis_latest_count"] = len(detections)
                        break
                except Exception as error:
                    st.session_state["video_analysis_running"] = False
                    st.session_state["video_analysis_status"] = "error"
                    st.session_state["video_analysis_error"] = str(error)
                    release_uploaded_video()
                    st.rerun()

            latest_frame = st.session_state.get("video_analysis_latest_frame")
            if latest_frame is not None:
                st.image(latest_frame, width="stretch")
                st.metric("Frame processed", st.session_state["video_analysis_frame_index"])
                st.metric("Potholes in current frame", st.session_state["video_analysis_latest_count"])

        render_video_frames()

        status = st.session_state.get("video_analysis_status")
        if status == "complete":
            st.success(
                "Video analysis complete. "
                f"Total detections: {st.session_state['video_analysis_total_detections']}"
            )
        elif status == "stopped":
            st.info(
                "Video analysis stopped. "
                f"Detections collected: {st.session_state['video_analysis_total_detections']}"
            )

        frame_counts = st.session_state.get("video_analysis_frame_counts")
        if frame_counts:
            frame_counts_df = pd.DataFrame(frame_counts, columns=VIDEO_FRAME_COUNT_COLUMNS)
            st.dataframe(frame_counts_df, width="stretch")
            st.download_button(
                "Download per-frame counts (CSV)",
                data=frame_counts_df.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_frame_counts.csv",
                mime="text/csv",
                key="video-frame-counts-download",
            )

        rows = st.session_state.get("video_analysis_rows")
        if rows is not None:
            results = pd.DataFrame(rows, columns=VIDEO_RESULT_COLUMNS)
            st.download_button(
                "Download detection data (CSV)",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_detections.csv",
                mime="text/csv",
                key="video-detections-download",
            )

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
