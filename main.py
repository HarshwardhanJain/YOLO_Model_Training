from ultralytics import YOLO
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = YOLO("yolov8n.yaml").to(device)  # Move model to GPU
results = model.train(data="config.yaml", epochs=10, device=0, batch=4)
