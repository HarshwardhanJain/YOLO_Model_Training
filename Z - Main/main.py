from ultralytics import YOLO

# Load YOLO model on CPU
model = YOLO(r"Z - Main\yolov8n.pt")

# Train the model on CPU
results = model.train(data="Z - Main/config_test.yaml", epochs=5, imgsz=416, device='cpu')
