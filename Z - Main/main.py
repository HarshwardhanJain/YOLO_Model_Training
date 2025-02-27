from ultralytics import YOLO
import torch

# Ensure CUDA is available and select GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load the YOLO model and move it to GPU
model = YOLO("yolov8n.yaml").to(device)

# Train the model on GPU
results = model.train(data="config.yaml", epochs=1, device=device)
