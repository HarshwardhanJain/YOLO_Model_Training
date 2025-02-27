from ultralytics import YOLO

# Load the YOLO model (no need to move it to GPU)
model = YOLO("yolov8n.yaml")

# Train the model on CPU
results = model.train(data=r"Z - Main\config_test.yaml", epochs=1, device="cpu")

print("Training completed on CPU.")
