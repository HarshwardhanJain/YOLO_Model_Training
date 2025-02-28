from ultralytics import YOLO

# Load YOLO model on CPU
model = YOLO("yolov8n.yaml")

# Train the model on CPU
results = model.train(data="Z - Main/config_test.yaml", epochs=5)
