from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    model_path = PROJECT_ROOT / "models" / "pothole_best.pt"
    data_yaml = PROJECT_ROOT / "pothole.yaml"

    if not model_path.exists():
        raise RuntimeError("Trained model not found. Run scripts/train.py first.")
    if not data_yaml.exists():
        raise RuntimeError("Dataset configuration not found. Run scripts/prepare_dataset.py first.")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=416,
        device="cpu",
        plots=True,
    )

    print("Test precision:", metrics.results_dict.get("metrics/precision(B)"))
    print("Test recall:", metrics.results_dict.get("metrics/recall(B)"))
    print("Test mAP50:", metrics.results_dict.get("metrics/mAP50(B)"))
    print("Test mAP50-95:", metrics.results_dict.get("metrics/mAP50-95(B)"))


if __name__ == "__main__":
    main()
