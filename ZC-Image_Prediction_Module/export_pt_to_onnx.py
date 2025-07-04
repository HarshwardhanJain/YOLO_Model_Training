import os
from ultralytics import YOLO

# ----------- User-Controlled Paths -----------
pt_path = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model\best.pt"
output_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model"  # desired output directory
onnx_filename = "converted_model.onnx"
# --------------- User-Defined Parameters ---------------
imgsz = 640

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Load YOLO model
model = YOLO(pt_path)

# Export to ONNX with dynamic shape and opset 12
exported_model = model.export(
    format="onnx",
    imgsz=imgsz,
    dynamic=True,
    opset=12,
    half=False,  # set True if you want FP16 and your target supports it
    device="cuda" if model.device.type == "cuda" else "cpu"
)

# Move exported file to your custom output directory
exported_path = os.path.join(os.path.dirname(exported_model), "best.onnx")
target_path = os.path.join(output_dir, onnx_filename)
os.replace(exported_path, target_path)

print(f"ONNX model exported to:\n{target_path}")
