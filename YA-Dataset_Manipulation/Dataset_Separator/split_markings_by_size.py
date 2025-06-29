import os
import shutil
from tqdm import tqdm

IMAGES_ROOT = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\images"
LABELS_ROOT = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\labels"

MARKING_CLASSES = {6, 7}  # D43=6, D44=7

OUTPUT_ROOT = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\Markings_Split"
SMALL_FOLDER = os.path.join(OUTPUT_ROOT, "small_markings")
LARGE_FOLDER = os.path.join(OUTPUT_ROOT, "large_markings")

os.makedirs(SMALL_FOLDER, exist_ok=True)
os.makedirs(LARGE_FOLDER, exist_ok=True)

def parse_yolo_label(label_path):
    labels = []
    if not os.path.exists(label_path):
        return labels
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            cls_id = int(float(parts[0]))
            bbox = list(map(float, parts[1:5]))
            labels.append((cls_id, bbox))
    return labels

def bbox_area(bbox):
    return bbox[2] * bbox[3]  # normalized width * height

def process_split(split):
    images_dir = os.path.join(IMAGES_ROOT, split)
    labels_dir = os.path.join(LABELS_ROOT, split)

    all_areas = []

    label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]

    # Calculate average marking bbox area
    for label_file in label_files:
        label_path = os.path.join(labels_dir, label_file)
        labels = parse_yolo_label(label_path)
        for cls_id, bbox in labels:
            if cls_id in MARKING_CLASSES:
                all_areas.append(bbox_area(bbox))

    if not all_areas:
        print(f"No marking boxes found in {split}. Skipping.")
        return

    avg_area = sum(all_areas) / len(all_areas)
    print(f"\nAverage marking bbox area in {split}: {avg_area:.6f}")

    # Setup output directories
    small_img_out = os.path.join(SMALL_FOLDER, split)
    small_lbl_out = os.path.join(SMALL_FOLDER, split, "labels")
    large_img_out = os.path.join(LARGE_FOLDER, split)
    large_lbl_out = os.path.join(LARGE_FOLDER, split, "labels")

    os.makedirs(small_img_out, exist_ok=True)
    os.makedirs(small_lbl_out, exist_ok=True)
    os.makedirs(large_img_out, exist_ok=True)
    os.makedirs(large_lbl_out, exist_ok=True)

    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    print(f"Splitting {split} images and labels based on marking bbox area...")
    with tqdm(total=len(image_files), desc=f"Splitting {split}", unit="image") as pbar:
        for img_file in image_files:
            base_name = os.path.splitext(img_file)[0]
            label_path = os.path.join(labels_dir, base_name + ".txt")
            if not os.path.exists(label_path):
                pbar.update(1)
                continue
            labels = parse_yolo_label(label_path)
            marking_areas = [bbox_area(bbox) for cls_id, bbox in labels if cls_id in MARKING_CLASSES]
            if not marking_areas:
                pbar.update(1)
                continue
            max_area = max(marking_areas)

            if max_area < avg_area:
                shutil.copy2(os.path.join(images_dir, img_file), os.path.join(small_img_out, img_file))
                shutil.copy2(label_path, os.path.join(small_lbl_out, base_name + ".txt"))
            else:
                shutil.copy2(os.path.join(images_dir, img_file), os.path.join(large_img_out, img_file))
                shutil.copy2(label_path, os.path.join(large_lbl_out, base_name + ".txt"))
            pbar.update(1)

    print(f"Done splitting {split}.\n")

def main():
    splits = ["train", "val"]
    for split in splits:
        process_split(split)

if __name__ == "__main__":
    main()
