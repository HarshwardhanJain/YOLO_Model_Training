import os
import time
import csv
import traceback
from glob import glob
from ultralytics import YOLO
from tqdm import tqdm
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# ------------- User Config -------------
video_path = r"ZC-Image_Prediction_Module\videos\Original\input1.mp4"
# video_path = r"ZC-Image_Prediction_Module\videos\Original\input2.mp4"
output_base = r"ZC-Image_Prediction_Module\videos\Predicted_New\run1"
model_folder = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model"
conf = 0.25
line_width = 2
log_path = os.path.join(output_base, "log.txt")
csv_path = os.path.join(output_base, "inference_summary.csv")
use_half = False   # Use FP16 (half-precision) if available (works for .pt models)
# ----------------------------------------

os.makedirs(output_base, exist_ok=True)
model_files = []
for ext in ('*.pt', '*.onnx', '*.engine'):
    model_files.extend(glob(os.path.join(model_folder, ext)))

if not model_files:
    print(f"No model files found in {model_folder}")
    exit(1)

summaries = []
logf = open(log_path, "w")

def print_and_log(msg):
    print(msg)
    logf.write(msg + "\n")

def get_device(model):
    try:
        return str(model.device)
    except Exception:
        return "Unknown"

def get_model_type(model_path):
    ext = os.path.splitext(model_path)[1].lower()
    if ext == ".pt":
        return "PyTorch"
    elif ext == ".onnx":
        return "ONNX"
    elif ext == ".engine":
        return "TensorRT"
    else:
        return "Unknown"

torch_device = "cuda" if os.system("nvidia-smi >nul 2>&1") == 0 else "cpu"

for model_path in model_files:
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    outdir = output_base
    outname = model_name
    print_and_log(f"\n--- Running model: {model_name} ---")
    try:
        model_type = get_model_type(model_path)
        model = YOLO(model_path)
        device = torch_device if model_type in ("PyTorch", "ONNX") else "cuda"

        print_and_log(f"  Model type: {model_type}, Device: {device}")

        # Warm-up step to avoid slower first-run FPS
        try:
            model.predict(video_path, device=device, verbose=False, save=False, conf=conf)
            if device.startswith('cuda'):
                import torch
                torch.cuda.synchronize()
        except Exception as e:
            print_and_log(f"  Warm-up failed: {e}")

        # Get total frames for tqdm
        total_frames = None
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        except Exception:
            pass

        frame_times = []
        frame_count = 0
        start_time = time.perf_counter()

        predict_kwargs = dict(
            source=video_path,
            project=outdir,
            name=outname,
            save=True,
            conf=conf,
            line_width=line_width,
            stream=True,
            verbose=False,
            device=device
        )

        if use_half and model_type == "PyTorch" and device == "cuda":
            predict_kwargs["half"] = True

        preds = model.predict(**predict_kwargs)

        prev = time.perf_counter()
        for _ in tqdm(preds, desc=f"Inference ({model_name})", total=total_frames, leave=False):
            now = time.perf_counter()
            if frame_count > 0:
                frame_times.append(now - prev)
            prev = now
            frame_count += 1

        elapsed = time.perf_counter() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0

        # Filter out near-zero times to avoid divide-by-zero issues
        valid_frame_times = [t for t in frame_times if t > 1e-6]
        if len(valid_frame_times) < 2:
            min_fps = max_fps = median_fps = 0
        else:
            min_fps = 1 / max(valid_frame_times)
            max_fps = 1 / min(valid_frame_times)
            median_fps = 1 / np.median(valid_frame_times)

        # Detect both .mp4 and .avi output videos
        result_dir = os.path.join(outdir, outname)
        output_files = [f for f in os.listdir(result_dir) if f.lower().endswith(('.mp4', '.avi'))]
        if output_files:
            result_path = os.path.join(result_dir, output_files[0])
            output_status = "OK"
            print_and_log(f"  Output video found: {output_files[0]}")
        else:
            result_path = os.path.join(result_dir, os.path.basename(video_path))
            output_status = "FAILED (not saved)"

        summaries.append({
            "model": model_name,
            "type": model_type,
            "device": device,
            "frames": frame_count,
            "time_sec": round(elapsed, 2),
            "avg_fps": round(fps, 2),
            "min_fps": round(min_fps, 2),
            "max_fps": round(max_fps, 2),
            "median_fps": round(median_fps, 2),
            "output_status": output_status,
            "output": result_path
        })
        print_and_log(f"  Frames processed: {frame_count}")
        print_and_log(f"  Total time: {elapsed:.2f} s, Avg FPS: {fps:.2f}, Min FPS: {min_fps:.2f}, Max FPS: {max_fps:.2f}, Median FPS: {median_fps:.2f}")
        print_and_log(f"  Output status: {output_status}")
        print_and_log(f"  Output: {result_path}")

    except Exception as e:
        err = traceback.format_exc()
        summaries.append({
            "model": model_name,
            "type": get_model_type(model_path),
            "device": "N/A",
            "frames": 0,
            "time_sec": 0,
            "avg_fps": 0,
            "min_fps": 0,
            "max_fps": 0,
            "median_fps": 0,
            "output_status": f"FAILED: {e}",
            "output": "N/A"
        })
        print_and_log(f"  FAILED: {e}")
        logf.write(err + "\n")

logf.close()

# Print nicely formatted summary
print("\n========= Inference Summary =========")
for summary in summaries:
    if summary["frames"] > 0:
        print(
            f"Model: {summary['model']} | Type: {summary['type']} | Device: {summary['device']}\n"
            f"  Frames: {summary['frames']} | Time: {summary['time_sec']} s | Avg FPS: {summary['avg_fps']}\n"
            f"  Min FPS: {summary['min_fps']} | Max FPS: {summary['max_fps']} | Median FPS: {summary['median_fps']}\n"
            f"  Output status: {summary['output_status']}\n"
            f"  Output: {summary['output']}\n"
        )
    else:
        print(
            f"Model: {summary['model']} | Type: {summary['type']}\n"
            f"  FAILED: {summary['output_status']}\n"
        )
print("=====================================")

# Write CSV summary
with open(csv_path, "w", newline="") as csvfile:
    fieldnames = ["model", "type", "device", "frames", "time_sec", "avg_fps", "min_fps", "max_fps", "median_fps", "output_status", "output"]
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for s in summaries:
        writer.writerow(s)
print(f"\nSummary CSV saved to: {csv_path}")
print(f"Error log saved to: {log_path}")
