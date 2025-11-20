from ultralytics import YOLO
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_YAML = Path(__file__).resolve().parent / "data.yaml"
RUNS_DIR = Path(__file__).resolve().parent / "runs"

def main():
    model = YOLO("yolov8s.pt")  # uses pretrained YOLOv8 small model
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        project=str(RUNS_DIR),
        name="bird_drone_yolov8s",
    )

    print("Training complete. Check runs directory for results.")

if __name__ == "__main__":
    main()
