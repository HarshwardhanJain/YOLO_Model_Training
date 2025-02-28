from ultralytics import YOLO

# Load YOLO model on CPU
model = YOLO(r"Z - Main\yolov8s.pt")

# Train the model on CPU
results = model.train(data="Z - Main/config_test.yaml", epochs=20, imgsz=640, device='cpu')
