import os
import cv2
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# CONFIGURATION
MODEL_PATH = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_trained_model\best.pt"
INPUT_FOLDER = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Test_Data_Road_Cracks_270226"
OUTPUT_FOLDER = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Predicted_Test_Data_Road_Cracks_270226"

ANNOTATED_FOLDER = os.path.join(OUTPUT_FOLDER, "Detected")
NO_DAMAGE_FOLDER = os.path.join(OUTPUT_FOLDER, "No_Damage")
EXCEL_PATH = os.path.join(OUTPUT_FOLDER, "output_results.xlsx")

CONF_THRESHOLD = 0.10
IOU_THRESHOLD = 0.4
NUM_WORKERS = 8

SKIP_CLASSES = {"D44"}

# MODEL
model = YOLO(MODEL_PATH)
model.to("cuda")

model_lock = threading.Lock()

# FOLDERS
os.makedirs(ANNOTATED_FOLDER, exist_ok=True)
os.makedirs(NO_DAMAGE_FOLDER, exist_ok=True)

# IMAGE LIST (UNIQUE)
image_list = list(set(
    os.path.join(INPUT_FOLDER, f)
    for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
))

print(f"Total images: {len(image_list)}")

# IOU FUNCTION
def calculate_iou(b1, b2):
    x1, y1, x2, y2 = b1
    x1b, y1b, x2b, y2b = b2

    xi1, yi1 = max(x1, x1b), max(y1, y1b)
    xi2, yi2 = min(x2, x2b), min(y2, y2b)

    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = (x2 - x1)*(y2 - y1) + (x2b - x1b)*(y2b - y1b) - inter

    return inter / union if union else 0

# PROCESS FUNCTION
def process_image(img_path):
    img_name = os.path.basename(img_path)
    image = cv2.imread(img_path)

    # Inference
    with model_lock:
        results = model(img_path, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                        device=0, verbose=False)

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        cv2.imwrite(os.path.join(NO_DAMAGE_FOLDER, img_name), image)
        return [{
            "Image Name": img_name,
            "Damage Types": "No damage detected",
            "Confidences": "",
            "IoUs": "",
            "Bounding Boxes": ""
        }]

    # Filter classes
    valid = []
    for b in boxes:
        label = model.names[int(b.cls[0])]
        if label in SKIP_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, b.xyxy[0])
        valid.append({
            "bbox": (x1, y1, x2, y2),
            "label": label,
            "conf": float(b.conf[0])
        })

    if not valid:
        cv2.imwrite(os.path.join(NO_DAMAGE_FOLDER, img_name), image)
        return [{
            "Image Name": img_name,
            "Damage Types": "No damage detected",
            "Confidences": "",
            "IoUs": "",
            "Bounding Boxes": ""
        }]

    # IoU filtering
    filtered = []
    for v in valid:
        keep = True
        max_iou = 0

        for f in filtered:
            iou = calculate_iou(v["bbox"], f["bbox"])
            max_iou = max(max_iou, iou)
            if iou > IOU_THRESHOLD:
                keep = False
                break

        if keep:
            v["iou"] = max_iou
            filtered.append(v)

    # Draw + collect
    damage_types, confs, ious, bboxes = [], [], [], []

    for f in filtered:
        x1, y1, x2, y2 = f["bbox"]

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{f['label']} {f['conf']:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        damage_types.append(f["label"])
        confs.append(str(round(f["conf"], 3)))
        ious.append(str(round(f["iou"], 3)))
        bboxes.append(f"{x1},{y1},{x2},{y2}")

    # Save image
    cv2.imwrite(os.path.join(ANNOTATED_FOLDER, img_name), image)

    return [{
        "Image Name": img_name,
        "Damage Types": ", ".join(damage_types),
        "Confidences": ", ".join(confs),
        "IoUs": ", ".join(ious),
        "Bounding Boxes": " | ".join(bboxes)
    }]

# EXECUTION
records = []

with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
    futures = [executor.submit(process_image, p) for p in image_list]

    with tqdm(total=len(futures), desc="Processing") as pbar:
        for f in as_completed(futures):
            records.extend(f.result())
            pbar.update(1)

# SAVE EXCEL
pd.DataFrame(records).to_excel(EXCEL_PATH, index=False)

print("Done")
