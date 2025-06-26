import os
import shutil
import cv2
import albumentations as A
import xml.etree.ElementTree as ET
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import functools

NO_ROTATION_CLASSES = {0, 1, 2, 3}
AUGMENTATIONS_PER_IMAGE = 3

CLASS_NAMES = [
    "D00",  # 0
    "D01",  # 1
    "D10",  # 2
    "D11",  # 3
    "D20",  # 4
    "D40",  # 5
    "D43",  # 6
    "D44",  # 7
]

aug_no_rotation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RandomBrightnessContrast(p=0.2),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=0, p=0.5),
    A.RandomCrop(width=512, height=512, p=0.3),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

aug_with_rotation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RandomBrightnessContrast(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.7),
    A.RandomCrop(width=512, height=512, p=0.3),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

def parse_yolo_label(label_path):
    labels = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            cls_id = int(parts[0])
            bbox = list(map(float, parts[1:5]))
            labels.append((cls_id, bbox))
    return labels

def save_yolo_label(label_path, labels):
    with open(label_path, 'w') as f:
        for cls_id, bbox in labels:
            f.write(f"{cls_id} {' '.join(f'{x:.6f}' for x in bbox)}\n")

def augment_image_and_labels(img_path, label_path, output_img_path, output_label_path):
    img = cv2.imread(img_path)
    labels = parse_yolo_label(label_path)
    if not labels:
        return False

    class_ids = [cls_id for cls_id, _ in labels]
    use_no_rotation = any(cls in NO_ROTATION_CLASSES for cls in class_ids)
    transform = aug_no_rotation if use_no_rotation else aug_with_rotation

    bboxes = [bbox for _, bbox in labels]
    class_labels = class_ids

    augmented = transform(image=img, bboxes=bboxes, class_labels=class_labels)
    aug_img = augmented['image']
    aug_bboxes = augmented['bboxes']
    aug_class_labels = augmented['class_labels']

    cv2.imwrite(output_img_path, aug_img)
    save_yolo_label(output_label_path, list(zip(aug_class_labels, aug_bboxes)))
    return True

def copy_original_dataset(src_dir, dst_dir):
    if os.path.exists(dst_dir):
        print(f"Output directory {dst_dir} already exists. Please remove it or specify a new directory.")
        return False
    shutil.copytree(src_dir, dst_dir)
    print(f"Copied original dataset from {src_dir} to {dst_dir}")
    return True

def augment_single_image(img_file, images_dir, labels_dir, output_images_dir, output_labels_dir):
    base_name = os.path.splitext(img_file)[0]
    orig_img_path = os.path.join(images_dir, img_file)
    orig_label_path = os.path.join(labels_dir, base_name + ".txt")

    if not os.path.exists(orig_label_path):
        return

    shutil.copy2(orig_img_path, os.path.join(output_images_dir, img_file))
    shutil.copy2(orig_label_path, os.path.join(output_labels_dir, base_name + ".txt"))

    for i in range(1, AUGMENTATIONS_PER_IMAGE + 1):
        aug_img_name = f"{base_name}_aug{i}.jpg"
        aug_label_name = f"{base_name}_aug{i}.txt"
        aug_img_path = os.path.join(output_images_dir, aug_img_name)
        aug_label_path = os.path.join(output_labels_dir, aug_label_name)

        success = augment_image_and_labels(orig_img_path, orig_label_path, aug_img_path, aug_label_path)
        if not success:
            print(f"Skipping augmentation for {img_file} due to empty labels")

def augment_dataset_parallel(train_dir, val_dir, output_train_dir, output_val_dir):
    for split_dir, output_dir in [(train_dir, output_train_dir), (val_dir, output_val_dir)]:
        images_dir = os.path.join(split_dir, "images")
        labels_dir = os.path.join(split_dir, "labels")
        output_images_dir = os.path.join(output_dir, "images")
        output_labels_dir = os.path.join(output_dir, "labels")

        os.makedirs(output_images_dir, exist_ok=True)
        os.makedirs(output_labels_dir, exist_ok=True)

        image_files = [f for f in os.listdir(images_dir) if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]

        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            executor.map(
                functools.partial(
                    augment_single_image,
                    images_dir=images_dir,
                    labels_dir=labels_dir,
                    output_images_dir=output_images_dir,
                    output_labels_dir=output_labels_dir
                ),
                image_files
            )

def main():
    original_dataset_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset"
    new_dataset_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented"

    train_dir = os.path.join(original_dataset_root, "train")
    val_dir = os.path.join(original_dataset_root, "val")

    output_train_dir = os.path.join(new_dataset_root, "train")
    output_val_dir = os.path.join(new_dataset_root, "val")

    success = copy_original_dataset(original_dataset_root, new_dataset_root)
    if not success:
        return

    augment_dataset_parallel(train_dir, val_dir, output_train_dir, output_val_dir)

    print("Augmentation complete. New dataset ready at:", new_dataset_root)

if __name__ == "__main__":
    main()
