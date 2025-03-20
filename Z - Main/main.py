from ultralytics import YOLO

# Load YOLO model
model = YOLO(r"Z - Main\yolov8m.pt")

# Train with better settings
results = model.train(
    data="Z - Main/config_test.yaml",
    epochs=20,  # Train longer for better accuracy
    imgsz=640,  # Image size
    device="cpu",  # Keep CPU if no GPU available
    lr0=0.001,  # Lower learning rate for better stability
    batch=8,  # Increase if CPU allows
    workers=2,  # Number of dataloader workers
    patience=10,  # Early stopping
)
