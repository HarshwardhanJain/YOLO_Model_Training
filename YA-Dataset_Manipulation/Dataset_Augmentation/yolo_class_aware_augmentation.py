import os
import shutil
import cv2
import albumentations as A
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
from tqdm import tqdm
import random
import numpy as np
from collections import Counter

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

NO_ROTATION_CLASSES = {0, 1, 2, 3}

AUG_COUNT_PER_CLASS = {
    0: 1,
    1: 10,
    2: 5,
    3: 10,
    4: 5,
    5: 3,
    6: 3,
    7: 3,
}

AUG_PER_COMMON_CLASS = 3
UNDERSAMPLE_PROB_PER_CLASS = {
    0: 0.8,
    1: 0.0,
    2: 0.2,
    3: 0.0,
    4: 0.2,
    5: 0.5,
    6: 0.5,
    7: 0.5,
}
MAX_LABELS_PER_IMAGE = 3

CLASS_NAMES = [
    "D00", "D01", "D10", "D11", "D20", "D40", "D43", "D44"
]

PATCH_SIZE = 512

aug_no_rotation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RandomBrightnessContrast(p=0.2),
    A.Affine(translate_percent=0.05, scale=(0.9, 1.1), rotate=0, p=0.5),
    A.RandomCrop(width=PATCH_SIZE, height=PATCH_SIZE, p=0.3),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

aug_with_rotation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RandomBrightnessContrast(p=0.3),
    A.Affine(translate_percent=0.1, scale=(0.8, 1.2), rotate=(-15, 15), p=0.7),
    A.RandomCrop(width=PATCH_SIZE, height=PATCH_SIZE, p=0.3),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

def parse_yolo_label(label_path):
    labels = []
    try:
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(float(parts[0]))
                bbox = list(map(float, parts[1:5]))
                labels.append((cls_id, bbox))
    except Exception as e:
        return []
    return labels

def save_yolo_label(label_path, labels):
    try:
        with open(label_path, 'w') as f:
            for cls_id, bbox in labels:
                f.write(f"{int(cls_id)} {' '.join(f'{x:.6f}' for x in bbox)}\n")
    except Exception as e:
        pass

def contains_only_single_class(class_ids):
    unique_classes = set(class_ids)
    if len(unique_classes) == 1:
        return unique_classes.pop()
    return None

def extract_centered_patch(img, bbox, patch_size=PATCH_SIZE):
    h_img, w_img = img.shape[:2]
    x_c, y_c, w, h = bbox
    x_c_pix = int(x_c * w_img)
    y_c_pix = int(y_c * h_img)
    half_size = patch_size // 2

    x1 = max(0, x_c_pix - half_size)
    y1 = max(0, y_c_pix - half_size)
    x2 = min(w_img, x_c_pix + half_size)
    y2 = min(h_img, y_c_pix + half_size)
    patch = img[y1:y2, x1:x2]

    def adjust_bbox(bbox):
        bx, by, bw, bh = bbox
        bx_pix = bx * w_img
        by_pix = by * h_img
        new_x = (bx_pix - x1) / (x2 - x1)
        new_y = (by_pix - y1) / (y2 - y1)
        new_w = bw * w_img / (x2 - x1)
        new_h = bh * h_img / (y2 - y1)
        if 0 <= new_x <= 1 and 0 <= new_y <= 1:
            return [new_x, new_y, new_w, new_h]
        else:
            return None

    return patch, adjust_bbox

def augment_patch_and_save(patch, label_data, output_img_path, output_label_path, use_no_rotation):
    transform = aug_no_rotation if use_no_rotation else aug_with_rotation
    bboxes = [l[1] for l in label_data]
    class_labels = [l[0] for l in label_data]
    try:
        augmented = transform(image=patch, bboxes=bboxes, class_labels=class_labels)
    except Exception:
        return False
    aug_img = augmented['image']
    aug_bboxes = augmented['bboxes']
    aug_class_labels = augmented['class_labels']
    if len(aug_bboxes) == 0:
        return False
    cv2.imwrite(output_img_path, aug_img)
    save_yolo_label(output_label_path, list(zip(aug_class_labels, aug_bboxes)))
    return True

def process_single_image(img_file, images_dir, labels_dir, output_images_dir, output_labels_dir):
    stats = []
    base_name = os.path.splitext(img_file)[0]
    orig_img_path = os.path.join(images_dir, img_file)
    orig_label_path = os.path.join(labels_dir, base_name + ".txt")

    if not os.path.exists(orig_label_path):
        return stats

    labels = parse_yolo_label(orig_label_path)
    if len(labels) == 0 or len(labels) > MAX_LABELS_PER_IMAGE:
        return stats

    class_ids = [cls for cls, _ in labels]
    single_class = contains_only_single_class(class_ids)
    if single_class is not None:
        undersample_prob = UNDERSAMPLE_PROB_PER_CLASS.get(single_class, 0)
        if random.random() < undersample_prob:
            return stats

    img = cv2.imread(orig_img_path)
    thread_tasks = []
    with ThreadPoolExecutor(max_workers=4) as patch_executor:
        # --- Object-centric augmentation for rare classes ---
        for idx, (cls_id, bbox) in enumerate(labels):
            num_augs = AUG_COUNT_PER_CLASS.get(cls_id, AUG_PER_COMMON_CLASS)
            if num_augs > 1:
                for aug_idx in range(1, num_augs + 1):
                    patch, adjust = extract_centered_patch(img, bbox, patch_size=PATCH_SIZE)
                    new_labels = []
                    for cid, b in labels:
                        b2 = adjust(b)
                        if b2 is not None:
                            new_labels.append((cid, b2))
                    if not new_labels:
                        continue
                    patch_img_name = f"{base_name}_obj{idx}_cls{cls_id}_aug{aug_idx}.jpg"
                    patch_label_name = f"{base_name}_obj{idx}_cls{cls_id}_aug{aug_idx}.txt"
                    patch_img_path = os.path.join(output_images_dir, patch_img_name)
                    patch_label_path = os.path.join(output_labels_dir, patch_label_name)
                    use_no_rotation = cls_id in NO_ROTATION_CLASSES
                    task = patch_executor.submit(
                        augment_patch_and_save, patch, new_labels, patch_img_path, patch_label_path, use_no_rotation
                    )
                    thread_tasks.append(task)
                    stats.append(cls_id)

        # --- Standard copy/aug for all images (original, not cropped) ---
        shutil.copy2(orig_img_path, os.path.join(output_images_dir, img_file))
        shutil.copy2(orig_label_path, os.path.join(output_labels_dir, base_name + ".txt"))
        stats.extend(class_ids)
        for aug_idx in range(1, max(AUG_PER_COMMON_CLASS, 1)):
            aug_img_name = f"{base_name}_aug{aug_idx}.jpg"
            aug_label_name = f"{base_name}_aug{aug_idx}.txt"
            aug_img_path = os.path.join(output_images_dir, aug_img_name)
            aug_label_path = os.path.join(output_labels_dir, aug_label_name)
            use_no_rotation = any(cls in NO_ROTATION_CLASSES for cls in class_ids)
            task = patch_executor.submit(
                augment_patch_and_save, img, labels, aug_img_path, aug_label_path, use_no_rotation
            )
            thread_tasks.append(task)

        for _ in as_completed(thread_tasks):
            pass

    return stats

def create_balanced_dataset(images_root_dir, labels_root_dir, output_images_dir, output_labels_dir):
    max_workers = min(8, multiprocessing.cpu_count())

    for split in ["train", "val"]:
        images_dir = os.path.join(images_root_dir, split)
        labels_dir = os.path.join(labels_root_dir, split)
        output_images_split_dir = os.path.join(output_images_dir, split)
        output_labels_split_dir = os.path.join(output_labels_dir, split)

        os.makedirs(output_images_split_dir, exist_ok=True)
        os.makedirs(output_labels_split_dir, exist_ok=True)

        image_files = [f for f in os.listdir(images_dir) if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]

        stats_all = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for img_file in image_files:
                futures.append(
                    executor.submit(
                        process_single_image,
                        img_file,
                        images_dir,
                        labels_dir,
                        output_images_split_dir,
                        output_labels_split_dir,
                    )
                )
            for f in tqdm(as_completed(futures), total=len(futures), desc=f"Processing {split}"):
                result = f.result()
                if result:
                    stats_all.extend(result)

        print(f"\nClass distribution in {split} set after augmentation:")
        for idx, count in Counter(stats_all).items():
            print(f"  {CLASS_NAMES[idx]} ({idx}): {count}")
        print('-' * 48)

def main():
    original_images_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\images"
    original_labels_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\labels"
    new_dataset_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented"

    output_images_root = os.path.join(new_dataset_root, "images")
    output_labels_root = os.path.join(new_dataset_root, "labels")

    print("Creating balanced dataset with object-centric augmentation...")
    create_balanced_dataset(original_images_root, original_labels_root, output_images_root, output_labels_root)
    print("Balanced augmented dataset ready at:", new_dataset_root)

if __name__ == "__main__":
    main()
