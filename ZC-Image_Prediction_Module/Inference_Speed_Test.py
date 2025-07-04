import os
import time
import torch
from ultralytics import YOLO
from tqdm import tqdm
from glob import glob

# ----------- User-Controlled Paths -----------
model_base_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model"
img_dir = 'test_images'
imgsz = 640
# ---------------------------------------------

# Get all model formats
model_files = {
    'pt': None,
    'onnx': None,
    'engine': None
}
for file in os.listdir(model_base_dir):
    ext = os.path.splitext(file)[1].lower()
    if ext == '.pt':
        model_files['pt'] = os.path.join(model_base_dir, file)
    elif ext == '.onnx':
        model_files['onnx'] = os.path.join(model_base_dir, file)
    elif ext == '.engine':
        model_files['engine'] = os.path.join(model_base_dir, file)

# Load image paths
image_paths = glob(os.path.join(img_dir, '*'))
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def benchmark_model(model_path: str, format: str):
    print(f"\n🔍 Benchmarking {format.upper()} model: {os.path.basename(model_path)}")

    model = YOLO(model_path)

    # Warm-up
    _ = model.predict(image_paths[0], device=device, verbose=False, save=False, imgsz=imgsz)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Per-image benchmarking
    times = []
    for img_path in tqdm(image_paths, desc=f"Running {format.upper()}"):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()
        _ = model.predict(img_path, device=device, verbose=False, save=False, imgsz=imgsz, stream=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.time()
        times.append(end - start)

    # Summary
    avg = sum(times) / len(times)
    std = (sum((x - avg)**2 for x in times) / len(times))**0.5
    print(f"Total images: {len(image_paths)}")
    print(f"{format.upper()} - Avg time/image: {avg:.4f} s ± {std:.4f} s")
    print(f"{format.upper()} - FPS: {1 / avg:.2f}")

# Run available formats
for fmt, path in model_files.items():
    if path is not None:
        benchmark_model(path, fmt)
