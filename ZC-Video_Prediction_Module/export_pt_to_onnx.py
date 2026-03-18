import os
from ultralytics import YOLO

# ----------- User-Controlled Paths -----------
pt_path = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model\best.pt"
output_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model"
onnx_filename = "best.onnx"
imgsz = 640

os.makedirs(output_dir, exist_ok=True)

# Force model to CUDA if available
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO(pt_path)
model.to(device)

# Export to ONNX with opset 12 and dynamic axes
exported_path = model.export(
    format="onnx",
    imgsz=imgsz,
    dynamic=True,
    opset=12,
    half=False,
    device=device,
    simplify=True,  # Simplifies ONNX graph
    nms=True        # Adds NMS to ONNX output
)

# Move or rename ONNX to match desired filename/location
if isinstance(exported_path, (list, tuple)):
    exported_path = exported_path[0]
elif hasattr(exported_path, 'name'):
    exported_path = exported_path.name

exported_path = str(exported_path)
target_path = os.path.join(output_dir, onnx_filename)

# If Ultralytics puts file in output_dir already, only rename if needed
if os.path.abspath(exported_path) != os.path.abspath(target_path):
    os.replace(exported_path, target_path)

print(f"ONNX model exported to:\n{target_path}")
