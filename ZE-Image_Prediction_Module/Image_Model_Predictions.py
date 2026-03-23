import os
import cv2
import numpy as np
import openpyxl
from openpyxl import load_workbook
from ultralytics import YOLO
from tqdm import tqdm
import threading
import torch
from queue import Queue
from concurrent.futures import ThreadPoolExecutor

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
MODEL_PATH    = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_trained_model\best.pt"
INPUT_FOLDER  = r"E:\YOLO-Quick-Setup\Complaints_images_17_02_26"
OUTPUT_FOLDER = r"E:\YOLO-Quick-Setup\Predicted_2_Complaints_images_17_02_26"

ANNOTATED_FOLDER = os.path.join(OUTPUT_FOLDER, "Detected")
NO_DAMAGE_FOLDER = os.path.join(OUTPUT_FOLDER, "No_Damage")
EXCEL_PATH       = os.path.join(OUTPUT_FOLDER, "output_results.xlsx")

CONF_THRESHOLD  = 0.25
IOU_THRESHOLD   = 0.4
BATCH_SIZE      = 64
SKIP_CLASSES    = {"D44"}

RAM_LOAD_WORKERS  = 32   # threads for initial bulk RAM load
IO_WRITE_WORKERS  = 32   # threads for writing output images
EXCEL_BATCH_SIZE  = 500  # rows per Excel flush

COLUMNS = ["Image Name", "Damage Types", "Confidences", "IoUs", "Bounding Boxes"]

# ── GPU SETUP ─────────────────────────────────────────────────────────────────
NUM_GPUS = torch.cuda.device_count()
print(f"GPUs detected: {NUM_GPUS}")
for i in range(NUM_GPUS):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

models = [YOLO(MODEL_PATH) for _ in range(NUM_GPUS)]
for i, m in enumerate(models):
    m.to(f"cuda:{i}")

# ── OUTPUT FOLDERS ────────────────────────────────────────────────────────────
os.makedirs(ANNOTATED_FOLDER, exist_ok=True)
os.makedirs(NO_DAMAGE_FOLDER, exist_ok=True)

# ── EXCEL SETUP ───────────────────────────────────────────────────────────────
wb = openpyxl.Workbook()
ws = wb.active
ws.append(COLUMNS)
wb.save(EXCEL_PATH)
print(f"Excel created: {EXCEL_PATH}")

# ── IMAGE LIST ────────────────────────────────────────────────────────────────
image_list = list(set(
    os.path.join(INPUT_FOLDER, f)
    for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
))
total = len(image_list)
print(f"Total images: {total}")

# ── STEP 1: LOAD ENTIRE DATASET INTO RAM ─────────────────────────────────────
# You have ~1.9TB free RAM — load everything once, never touch disk again
print(f"\nLoading all {total} images into RAM using {RAM_LOAD_WORKERS} threads...")
image_store = {}   # { img_name: np.ndarray }
image_store_lock = threading.Lock()

def load_one_to_ram(path):
    img = cv2.imread(path)
    if img is not None:
        name = os.path.basename(path)
        with image_store_lock:
            image_store[name] = img

with ThreadPoolExecutor(max_workers=RAM_LOAD_WORKERS) as pool:
    list(tqdm(
        pool.map(load_one_to_ram, image_list),
        total=total,
        desc="Loading to RAM",
        unit="img"
    ))

ram_names = list(image_store.keys())
print(f"Loaded {len(ram_names)} images into RAM. Starting inference...\n")

# ── HELPERS ───────────────────────────────────────────────────────────────────
def chunked(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def calculate_iou(b1, b2):
    xi1, yi1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    xi2, yi2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = ((b1[2]-b1[0])*(b1[3]-b1[1]) +
             (b2[2]-b2[0])*(b2[3]-b2[1]) - inter)
    return inter / union if union else 0

# ── PIPELINE QUEUES ───────────────────────────────────────────────────────────
# RAM → GPU: batches of (img_name, img_array) — no disk read, pure memory copy
inference_queue = Queue(maxsize=16)

# GPU → Post-process: batches of (img_name, img_array, result)
result_queue = Queue(maxsize=16)

# Post-process → Excel writer
excel_queue = Queue()

SENTINEL = None

# ── STAGE 1: RAM BATCHER (feeds GPU from memory) ──────────────────────────────
def stage1_ram_batcher():
    """Slice image_store into batches and push straight to inference queue."""
    for batch_names in chunked(ram_names, BATCH_SIZE):
        batch = [(name, image_store[name]) for name in batch_names]
        inference_queue.put(batch)
    for _ in range(NUM_GPUS):
        inference_queue.put(SENTINEL)

# ── STAGE 2: GPU INFERENCE ────────────────────────────────────────────────────
def stage2_inference(gpu_id):
    m = models[gpu_id]

    while True:
        batch = inference_queue.get()
        if batch is SENTINEL:
            break

        names  = [item[0] for item in batch]
        images = [item[1] for item in batch]

        # Feed numpy arrays directly — skips all file I/O inside Ultralytics
        results = m(
            images,             # <-- numpy arrays, not file paths
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            device=gpu_id,
            verbose=False,
            stream=False
        )

        result_queue.put(list(zip(names, images, results)))

    result_queue.put(SENTINEL)

# ── POST-PROCESS ONE IMAGE ────────────────────────────────────────────────────
def postprocess_one(img_name, image, result):
    image = image.copy()   # don't mutate the RAM store
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return img_name, image, False, {
            "Image Name": img_name, "Damage Types": "No damage detected",
            "Confidences": "", "IoUs": "", "Bounding Boxes": ""
        }

    valid = []
    for b in boxes:
        label = models[0].names[int(b.cls[0])]
        if label in SKIP_CLASSES:
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        valid.append({"bbox": (x1,y1,x2,y2), "label": label, "conf": float(b.conf[0])})

    if not valid:
        return img_name, image, False, {
            "Image Name": img_name, "Damage Types": "No damage detected",
            "Confidences": "", "IoUs": "", "Bounding Boxes": ""
        }

    filtered = []
    for v in valid:
        keep, max_iou = True, 0
        for f in filtered:
            iou = calculate_iou(v["bbox"], f["bbox"])
            max_iou = max(max_iou, iou)
            if iou > IOU_THRESHOLD:
                keep = False
                break
        if keep:
            v["iou"] = max_iou
            filtered.append(v)

    damage_types, confs, ious, bboxes = [], [], [], []
    for f in filtered:
        x1, y1, x2, y2 = f["bbox"]
        cv2.rectangle(image, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(image, f"{f['label']} {f['conf']:.2f}",
                    (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
        damage_types.append(f["label"])
        confs.append(str(round(f["conf"], 3)))
        ious.append(str(round(f["iou"], 3)))
        bboxes.append(f"{x1},{y1},{x2},{y2}")

    return img_name, image, True, {
        "Image Name":     img_name,
        "Damage Types":   ", ".join(damage_types),
        "Confidences":    ", ".join(confs),
        "IoUs":           ", ".join(ious),
        "Bounding Boxes": " | ".join(bboxes)
    }

# ── STAGE 3: POST-PROCESS + ASYNC WRITE ──────────────────────────────────────
pbar = None

def stage3_postprocess():
    sentinels = 0
    with ThreadPoolExecutor(max_workers=IO_WRITE_WORKERS) as write_pool:
        while True:
            items = result_queue.get()
            if items is SENTINEL:
                sentinels += 1
                if sentinels == NUM_GPUS:
                    break
                continue

            with ThreadPoolExecutor(max_workers=16) as cpu_pool:
                processed = list(cpu_pool.map(lambda x: postprocess_one(*x), items))

            records = []
            for img_name, image, has_damage, record in processed:
                dest = ANNOTATED_FOLDER if has_damage else NO_DAMAGE_FOLDER
                write_pool.submit(cv2.imwrite, os.path.join(dest, img_name), image)
                records.append(record)

            excel_queue.put(records)
            if pbar:
                pbar.update(len(items))

    excel_queue.put(SENTINEL)

# ── EXCEL WRITER ──────────────────────────────────────────────────────────────
def excel_writer():
    buffer = []

    def flush():
        if not buffer:
            return
        wb = load_workbook(EXCEL_PATH)
        ws = wb.active
        for rec in buffer:
            ws.append([rec.get(col, "") for col in COLUMNS])
        wb.save(EXCEL_PATH)
        buffer.clear()

    while True:
        item = excel_queue.get()
        if item is SENTINEL:
            flush()
            break
        buffer.extend(item)
        if len(buffer) >= EXCEL_BATCH_SIZE:
            flush()

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pbar = tqdm(total=len(ram_names), desc="Inference", unit="img", dynamic_ncols=True)

    threads = []

    t = threading.Thread(target=stage1_ram_batcher, daemon=True)
    t.start(); threads.append(t)

    for gpu_id in range(NUM_GPUS):
        t = threading.Thread(target=stage2_inference, args=(gpu_id,), daemon=True)
        t.start(); threads.append(t)

    t = threading.Thread(target=stage3_postprocess, daemon=True)
    t.start(); threads.append(t)

    t = threading.Thread(target=excel_writer, daemon=True)
    t.start(); threads.append(t)

    for t in threads:
        t.join()

    pbar.close()
    print(f"\nDone. {len(ram_names)} images processed.")
    print(f"  Excel    : {EXCEL_PATH}")
    print(f"  Detected : {ANNOTATED_FOLDER}")
    print(f"  Clean    : {NO_DAMAGE_FOLDER}")
