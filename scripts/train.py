from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    data_yaml = PROJECT_ROOT / "pothole.yaml"
    if not data_yaml.exists():
        raise RuntimeError("Run scripts/download_dataset.py and scripts/prepare_dataset.py first.")

    checkpoint = PROJECT_ROOT / "runs" / "pothole_yolo11n" / "weights" / "last.pt"

    if checkpoint.exists():
        print(f"Resuming from checkpoint: {checkpoint}")
        model = YOLO(str(checkpoint))
        resume_training = True
    else:
        print("Starting a new YOLO11 Nano training run")
        model = YOLO("yolo11n.pt")
        resume_training = False

    results = model.train(
        data=str(data_yaml),
        epochs=10,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=2,
        project=str(PROJECT_ROOT / "runs"),
        name="pothole_yolo11n",
        exist_ok=True,
        patience=5,
        plots=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        erasing=0.4,
        resume=resume_training,
    )

    best_model = PROJECT_ROOT / "runs" / "pothole_yolo11n" / "weights" / "best.pt"
    target = PROJECT_ROOT / "models" / "pothole_best.pt"

    if best_model.exists():
        target.write_bytes(best_model.read_bytes())

    print(results)
    print(f"Best model saved to: {target}" if target.exists() else "Training completed but best.pt was not found.")


if __name__ == "__main__":
    main()
