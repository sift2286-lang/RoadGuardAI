# RoadGuard AI

RoadGuard AI is a complete real-time pothole detection system built with Python, YOLO11, OpenCV, Streamlit, and Streamlit WebRTC.

The application accepts road images, road videos, and live webcam frames. It draws pothole bounding boxes, reports confidence values and detection counts, and provides a Streamlit dashboard for testing and demonstration.

## Features

- Real-time webcam pothole detection
- Image upload and pothole visualization
- Video upload with frame-by-frame analysis
- Adjustable confidence and overlap thresholds
- Detection bounding boxes and confidence labels
- Detection table with coordinates and estimated box area
- YOLO dataset preparation and training scripts
- Public MIT-licensed source dataset
- CPU-compatible YOLO11 Nano training

## Dataset

This project uses the public **Pothole Detection Dataset (IVCNZ)**:

- 1,243 road images
- YOLO-format bounding-box labels
- Diverse pothole appearances and road regions
- MIT license
- Source: https://github.com/jaygala24/pothole-detection
- Paper: “Pothole Detection and Dimension Estimation System using Deep Learning (YOLO) and Image Processing,” IVCNZ 2020

The dataset is downloaded automatically by `scripts/download_dataset.py`.

## Project Structure

```text
RoadGuard-AI/
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── pothole.yaml                   # Generated YOLO dataset configuration
├── data/
│   ├── raw/                       # Downloaded source dataset
│   └── yolo/                      # YOLO train/val/test folders
├── models/
│   ├── README.md
│   └── pothole_best.pt            # Generated trained model
├── scripts/
│   ├── download_dataset.py        # Download public dataset
│   ├── prepare_dataset.py         # Split and organize YOLO dataset
│   └── train.py                   # Train YOLO11 Nano model
├── src/
│   ├── detector.py                # YOLO inference and annotations
│   └── video_processor.py         # WebRTC live-camera processor
└── runs/                          # Training outputs
```

## Requirements

- Windows 10 or newer
- Python 3.11
- A webcam for live detection
- Internet access for downloading the dataset and YOLO weights
- Modern browser such as Chrome or Edge

## Installation

Open PowerShell in the project directory.

### 1. Install Python 3.11

```powershell
winget install -e --id Python.Python.3.11
```

Verify:

```powershell
py -3.11 --version
```

### 2. Create a virtual environment

```powershell
cd "c:\Users\PC ZONE\ai-gym-coach"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Download and Prepare the Dataset

Download the public dataset:

```powershell
python scripts/download_dataset.py
```

Convert it into an 80/10/10 training split:

```powershell
python scripts/prepare_dataset.py
```

This creates:

```text
data/yolo/images/train
data/yolo/images/val
data/yolo/images/test
data/yolo/labels/train
data/yolo/labels/val
data/yolo/labels/test
pothole.yaml
```

## Train the AI Model

Start training with the included CPU configuration:

```powershell
python scripts/train.py
```

The training script:

- Downloads YOLO11 Nano weights if needed
- Trains for 10 epochs at 640-pixel resolution with road-oriented augmentation
- Uses a 416-pixel input image size
- Uses batch size 8
- Applies early stopping and saves training plots
- Copies the best checkpoint to `models/pothole_best.pt`

Training may take several hours on CPU. GPU training can be enabled by changing `device="cpu"` in `scripts/train.py` to a CUDA device such as `0`.

## Evaluate the Model

After training, measure the model on the held-out test split:

```powershell
python scripts/evaluate.py
```

The evaluation reports precision, recall, mAP50, and mAP50-95.

## Run the Application

```powershell
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open:

```text
http://127.0.0.1:8501
```

## Streamlit Community Cloud

When deploying or editing the app on Community Cloud, select **Python 3.11** in **Advanced settings**. Community Cloud's Python-version setting is configured in the deployment UI. The root `packages.txt` installs `libgl1`, which the Linux `opencv-python` wheel needs to import `cv2`.

## Using the System

### Image Detection

Upload a JPG, PNG, or WebP road image to view pothole bounding boxes and confidence scores.

### Video Detection

Upload an MP4, AVI, MOV, or MKV road video. By default, every frame is analyzed; adjust the frame-processing interval to skip frames if needed. Click **Start video analysis** to begin. Use **Stop video analysis** to stop early; per-frame pothole counts and detection details can be downloaded as CSV.

### Live Camera

Open the Live Camera tab and allow browser camera access. Detection runs through WebRTC and overlays pothole predictions on each processed frame.

## Detection Settings

- **Confidence threshold:** Minimum confidence for accepting a prediction
- **Overlap threshold:** Controls duplicate bounding-box suppression

Higher confidence thresholds reduce false positives but may miss smaller potholes. Lower thresholds detect more objects but can increase false alarms.

## External Model Weights

The primary model can use the public YOLOv8 pothole checkpoint trained by Muhammad Safian:

- Source: https://github.com/MuhammadSafian/YOLO-Pothole-Detection-Model
- Model file: `models/pothole_external_best.pt`
- Local benchmark: 20 held-out IVCNZ images produced 36.1% recall, 43.5% precision, and 39.5% F1 at 25% confidence
- The original code and model license should be reviewed before commercial redistribution

## Dataset Citation

```bibtex
@INPROCEEDINGS{9290547,
  author={Chitale, Pranjal A. and Kekre, Kaustubh Y. and Shenai, Hrishikesh and Karani, Ruhina and Gala, Jay P.},
  booktitle={2020 35th International Conference on Image and Vision Computing New Zealand (IVCNZ)},
  title={Pothole Detection and Dimension Estimation System using Deep Learning (YOLO) and Image Processing},
  year={2020},
  doi={10.1109/IVCNZ51579.2020.9290547}
}
```

## Troubleshooting

### Model not found

Run:

```powershell
python scripts/prepare_dataset.py
python scripts/train.py
```

Confirm `models/pothole_best.pt` exists.

### Camera is not available

- Allow camera permission in the browser.
- Close applications currently using the webcam.
- Test the webcam outside the app.
- Use HTTPS or localhost for WebRTC access.

### Training is slow

- Use fewer epochs for a quick test.
- Reduce `imgsz` from 640 to 480.
- Increase batch size only if memory allows.
- Use an NVIDIA GPU with the CUDA-enabled PyTorch build.

### Missing dataset

Run `python scripts/download_dataset.py` and check `data/raw` for downloaded images and label files.

## Limitations

Pothole detection is sensitive to lighting, road distance, weather, camera resolution, occlusion, and surface patterns. Predictions should support—not replace—official road inspection and municipal safety procedures.

## License

The application code should receive a project license before public distribution. The included source dataset is MIT-licensed, subject to the dataset repository terms and required citation.
