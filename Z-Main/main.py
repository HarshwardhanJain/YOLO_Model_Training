from ultralytics import YOLO

def train_model():
    # Load YOLO model
    model = YOLO(r"Z - Main\yolov8m.pt")

    # Train with specified settings
    results = model.train(
        data="Z - Main/config_test.yaml",
        epochs=20,
        imgsz=640,
        device="cuda",  # Use 'cpu' if GPU is unavailable
        lr0=0.001,
        batch=8,
        workers=1,
        patience=10,
    )

if __name__ == '__main__':
    train_model()
