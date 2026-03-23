"""
YOLO Dataset Preparation Script
================================
Reads output_results.xlsx, copies damaged images from the source folder,
generates YOLO-format label .txt files, splits into train/val sets,
and writes a data.yaml for YOLOv8/YOLO11 training.

Usage:
    python prepare_yolo_dataset.py

Configure the paths in the CONFIG section below before running.
"""

import shutil
import random
import pandas as pd
from pathlib import Path
from PIL import Image

# ─────────────────────────────────────────────
# CONFIG — edit these before running
# ─────────────────────────────────────────────
EXCEL_PATH      = r"E:\YOLO-Quick-Setup\Predicted_Complaints_images_17_02_26\output_results.xlsx"
INPUT_IMAGE_DIR = r"E:\YOLO-Quick-Setup\Complaints_images_17_02_26"
OUTPUT_DIR      = r"E:\YOLO-Quick-Setup\Indian_Roads_yolo_Dataset"
TRAIN_SPLIT     = 0.8
RANDOM_SEED     = 42
# ─────────────────────────────────────────────

# Road damage class mapping (RDD2022 standard) — D43 excluded
CLASS_MAP = {
    "D00": 0,   # Longitudinal Crack
    "D10": 1,   # Transverse Crack
    "D20": 2,   # Alligator Crack
    "D40": 3,   # Pothole
}

SKIP_CLASSES = {"D43"}  # These damage types will be ignored

CLASS_NAMES = {v: k for k, v in CLASS_MAP.items()}


def get_image_size(img_path):
    """Return (width, height) of image using PIL."""
    with Image.open(img_path) as img:
        return img.size  # (width, height)


def parse_bboxes(bbox_str):
    """Parse '335,175,375,235 | 8,287,174,446' into list of (x1,y1,x2,y2) tuples."""
    boxes = []
    if pd.isna(bbox_str):
        return boxes
    for part in str(bbox_str).split("|"):
        coords = [int(c.strip()) for c in part.strip().split(",")]
        if len(coords) == 4:
            boxes.append(tuple(coords))
    return boxes


def parse_damage_types(dtype_str):
    """Parse 'D40, D40, D20' into list of strings."""
    if pd.isna(dtype_str) or dtype_str.strip() == "No damage detected":
        return []
    return [t.strip() for t in str(dtype_str).split(",")]


def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """Convert absolute (x1,y1,x2,y2) to YOLO normalised (cx,cy,w,h)."""
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    cx, cy, w, h = [max(0.0, min(1.0, v)) for v in (cx, cy, w, h)]
    return cx, cy, w, h


def main():
    random.seed(RANDOM_SEED)

    print("📖  Reading Excel file …")
    df = pd.read_excel(EXCEL_PATH)
    damaged = df[df["Damage Types"] != "No damage detected"].copy()
    damaged = damaged[damaged["Bounding Boxes"].notna()].reset_index(drop=True)
    print(f"    Found {len(damaged)} rows with damage annotations.")

    # ── Build output folder structure ─────────────────────────────────────
    out = Path(OUTPUT_DIR)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels"  / split).mkdir(parents=True, exist_ok=True)

    # ── Shuffle and split ─────────────────────────────────────────────────
    indices = list(range(len(damaged)))
    random.shuffle(indices)
    split_at  = int(len(indices) * TRAIN_SPLIT)
    train_idx = set(indices[:split_at])

    copied = skipped = label_errors = 0

    print("🔄  Processing images and labels …")
    for i, row in damaged.iterrows():
        img_name   = row["Image Name"]
        dtype_list = parse_damage_types(row["Damage Types"])
        bbox_list  = parse_bboxes(row["Bounding Boxes"])

        if len(dtype_list) != len(bbox_list):
            label_errors += 1
            print(f"  ⚠️  Mismatch in {img_name}: {len(dtype_list)} types vs {len(bbox_list)} boxes — skipping")
            continue

        # Warn and skip truly unknown classes (not in CLASS_MAP and not in SKIP_CLASSES)
        truly_unknown = [d for d in dtype_list if d not in CLASS_MAP and d not in SKIP_CLASSES]
        if truly_unknown:
            print(f"  ⚠️  Unknown class(es) {truly_unknown} in {img_name} — skipping")
            label_errors += 1
            continue

        src_img = Path(INPUT_IMAGE_DIR) / img_name
        if not src_img.exists():
            skipped += 1
            continue

        # ── Read actual image dimensions ───────────────────────────────────
        try:
            img_w, img_h = get_image_size(src_img)
        except Exception as e:
            print(f"  ⚠️  Could not read size of {img_name}: {e} — skipping")
            skipped += 1
            continue

        split      = "train" if i in train_idx else "val"
        dst_img    = out / "images" / split / img_name
        label_name = Path(img_name).stem + ".txt"
        dst_label  = out / "labels" / split / label_name

        # Write YOLO label file — skip any D43 annotations
        lines = []
        for dtype, (x1, y1, x2, y2) in zip(dtype_list, bbox_list):
            if dtype in SKIP_CLASSES:
                continue
            cls_id = CLASS_MAP[dtype]
            cx, cy, w, h = xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        # Skip image entirely if all annotations were D43
        if not lines:
            skipped += 1
            continue

        shutil.copy2(src_img, dst_img)
        dst_label.write_text("\n".join(lines))
        copied += 1

    # ── Count actual train/val split ──────────────────────────────────────
    n_train = len(list((out / "images" / "train").iterdir()))
    n_val   = len(list((out / "images" / "val").iterdir()))

    # ── Write data.yaml ───────────────────────────────────────────────────
    yaml_lines = [
        f"path: {out.resolve()}",
        f"train: images/train",
        f"val:   images/val",
        f"",
        f"nc: {len(CLASS_MAP)}",
        f"names: {[CLASS_NAMES[i] for i in range(len(CLASS_MAP))]}",
        f"",
        f"# Class descriptions",
        f"# D00 - Longitudinal Crack",
        f"# D10 - Transverse Crack",
        f"# D20 - Alligator Crack",
        f"# D40 - Pothole",
        f"# D43 - Cross Walk Blur (excluded from training)",
    ]
    (out / "data.yaml").write_text("\n".join(yaml_lines))

    # ── Summary ───────────────────────────────────────────────────────────
    print()
    print("✅  Dataset created successfully!")
    print(f"    Output folder : {out.resolve()}")
    print(f"    Train images  : {n_train}")
    print(f"    Val   images  : {n_val}")
    print(f"    Skipped (img not found / D43-only / read error) : {skipped}")
    print(f"    Skipped (label errors)                          : {label_errors}")
    print()
    print("📂  Folder structure:")
    print(f"    {OUTPUT_DIR}/")
    print(f"    ├── images/")
    print(f"    │   ├── train/   ({n_train} images)")
    print(f"    │   └── val/     ({n_val} images)")
    print(f"    ├── labels/")
    print(f"    │   ├── train/   ({n_train} .txt files)")
    print(f"    │   └── val/     ({n_val} .txt files)")
    print(f"    └── data.yaml")
    print()
    print("🚀  To fine-tune your existing model:")
    print(f"    yolo detect train data={out.resolve()}\\data.yaml model=<your_best.pt> epochs=50 imgsz=640")
    print()
    print("    Or to train from scratch with YOLOv8:")
    print(f"    yolo detect train data={out.resolve()}\\data.yaml model=yolov8n.pt epochs=50 imgsz=640")


if __name__ == "__main__":
    main()
