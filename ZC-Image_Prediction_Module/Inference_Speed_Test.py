import os
import time
import torch
from ultralytics import YOLO
from tqdm import tqdm
from glob import glob
import numpy as np

# --- ENGINE (.engine) support ---
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False

import cv2

# ----------- User-Controlled Paths -----------
model_base_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model"
img_dir = 'test_images'
output_base_dir = r"ZC-Image_Prediction_Module\images\Predicted_New"
imgsz = 640
CONF_THRESH = 0.2
# ---------------------------------------------

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')

# Find all model files
model_files = {'pt': [], 'onnx': [], 'engine': []}
for file in os.listdir(model_base_dir):
    ext = os.path.splitext(file)[1].lower()[1:]
    if ext in model_files:
        model_files[ext].append(os.path.join(model_base_dir, file))

# Show what was found
print("Detected model files:")
for fmt, paths in model_files.items():
    print(f"  {fmt}:")
    for path in paths:
        print(f"    {path}")

if not any(model_files.values()):
    print("\n❌ No model files found in the directory!")
    exit(1)

image_paths = [p for p in glob(os.path.join(img_dir, '*')) if p.lower().endswith(IMAGE_EXTENSIONS)]

print(f"\nDetected {len(image_paths)} image(s) in {img_dir}:")
if len(image_paths) < 1:
    print("\n❌ No images found in the test_images folder!")
    exit(1)
else:
    for img in image_paths:
        print("  ", img)

os.makedirs(output_base_dir, exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def draw_boxes_ultralytics(result, img):
    """Draw bounding boxes from Ultralytics result on the image (in-place)."""
    return result.plot()  # returns an annotated image

def benchmark_model(model_path: str, format: str):
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    save_dir = os.path.join(output_base_dir, f"{model_name}_{format}")
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n🔍 Benchmarking {format.upper()} model: {os.path.basename(model_path)}")
    if format == 'engine':
        if not TRT_AVAILABLE:
            print("❌ TensorRT not available (pycuda/tensorrt not installed). Skipping .engine benchmarking.")
            return
        benchmark_trt_engine(model_path, save_dir)
        return

    model = YOLO(model_path)
    # Warmup
    _ = model.predict(image_paths[0], device=device, verbose=False, save=False, imgsz=imgsz)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for img_path in tqdm(image_paths, desc=f"Running {format.upper()}"):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()
        results = model.predict(img_path, device=device, verbose=False, save=False, imgsz=imgsz, stream=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.time()
        times.append(end - start)
        # Save annotated image
        if hasattr(results[0], "plot"):  # Ultralytics
            annotated = results[0].plot()
            out_img_name = os.path.basename(img_path)
            out_path = os.path.join(save_dir, out_img_name)
            cv2.imwrite(out_path, annotated)
    avg = sum(times) / len(times)
    std = (sum((x - avg) ** 2 for x in times) / len(times)) ** 0.5
    print(f"Total images: {len(image_paths)}")
    print(f"{format.upper()} - Avg time/image: {avg:.4f} s ± {std:.4f} s")
    print(f"{format.upper()} - FPS: {1 / avg:.2f}")

# ----------------
# TensorRT .engine
# ----------------
def preprocess_image_trt(img_path, shape=(640, 640)):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, shape)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # CHW
    img = np.expand_dims(img, axis=0)
    return img

def postprocess_output_trt(output, input_hw=(640, 640), orig_hw=(640, 640), conf_thres=0.2):
    arr = output
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape[-1] != 6:
        arr = arr.reshape(-1, 6)
    arr = arr[~np.isnan(arr).any(axis=1)]
    arr = arr[~np.isinf(arr).any(axis=1)]
    arr = arr[(arr[:,2]>arr[:,0]) & (arr[:,3]>arr[:,1])]
    arr = arr[(arr[:,0]>=0) & (arr[:,1]>=0)]
    arr = arr[(arr[:,4] > conf_thres) & (arr[:,4] <= 1.0)]
    # Scale boxes to original image size
    scale_x = orig_hw[0] / input_hw[0]
    scale_y = orig_hw[1] / input_hw[1]
    arr[:, [0,2]] *= scale_x
    arr[:, [1,3]] *= scale_y
    return arr

def draw_boxes_engine(img, arr):
    img_draw = img.copy()
    for box in arr:
        x1, y1, x2, y2, conf, cls_id = box
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        cls_id = int(cls_id)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_draw, f"ID:{cls_id} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return img_draw

def benchmark_trt_engine(engine_path, save_dir):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    # Input/output info
    input_binding = engine[0]
    output_binding = engine[1]
    input_shape = engine.get_binding_shape(input_binding)
    output_shape = engine.get_binding_shape(output_binding)
    input_size = trt.volume(input_shape)
    output_size = trt.volume(output_shape)
    input_dtype = trt.nptype(engine.get_binding_dtype(input_binding))
    output_dtype = trt.nptype(engine.get_binding_dtype(output_binding))
    d_input = cuda.mem_alloc(input_size * np.dtype(input_dtype).itemsize)
    d_output = cuda.mem_alloc(output_size * np.dtype(output_dtype).itemsize)
    bindings = [int(d_input), int(d_output)]
    h_input = cuda.pagelocked_empty(input_size, input_dtype)
    h_output = cuda.pagelocked_empty(output_size, output_dtype)
    # Warmup
    img = preprocess_image_trt(image_paths[0], (imgsz, imgsz))
    np.copyto(h_input, img.ravel())
    cuda.memcpy_htod(d_input, h_input)
    context.execute_v2(bindings)
    cuda.Context.synchronize()
    # Timing and save annotated
    times = []
    for img_path in tqdm(image_paths, desc="Running ENGINE"):
        img = preprocess_image_trt(img_path, (imgsz, imgsz))
        np.copyto(h_input, img.ravel())
        cuda.memcpy_htod(d_input, h_input)
        start = time.time()
        context.execute_v2(bindings)
        cuda.Context.synchronize()
        end = time.time()
        times.append(end - start)
        cuda.memcpy_dtoh(h_output, d_output)
        # Post-process
        orig_img = cv2.imread(img_path)
        orig_h, orig_w = orig_img.shape[:2]
        arr = postprocess_output_trt(h_output.copy(), input_hw=(imgsz, imgsz), orig_hw=(orig_w, orig_h), conf_thres=CONF_THRESH)
        result_img = draw_boxes_engine(orig_img, arr)
        out_img_name = os.path.basename(img_path)
        out_path = os.path.join(save_dir, out_img_name)
        cv2.imwrite(out_path, result_img)
    avg = sum(times) / len(times)
    std = (sum((x - avg) ** 2 for x in times) / len(times)) ** 0.5
    print(f"Total images: {len(image_paths)}")
    print(f"ENGINE - Avg time/image: {avg:.4f} s ± {std:.4f} s")
    print(f"ENGINE - FPS: {1 / avg:.2f}")

for fmt, paths in model_files.items():
    for path in paths:
        benchmark_model(path, fmt)
