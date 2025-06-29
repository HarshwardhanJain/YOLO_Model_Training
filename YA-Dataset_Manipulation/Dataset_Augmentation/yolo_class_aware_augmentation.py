import os
import shutil
import cv2
import albumentations as A
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from tqdm import tqdm
import random


# Classes that should not be rotated during augmentation (example)
NO_ROTATION_CLASSES = {0, 1, 2, 3}

# Augmentation counts per class - increase for very rare classes
AUG_COUNT_PER_CLASS = {
    0: 1,  # Majority class, minimal augmentation, since we undersample heavily
    1: 10,  # Very rare, increase augmentations
    2: 5,
    3: 10,  # Very rare, increase augmentations
    4: 5,
    5: 3,
    6: 3,
    7: 3,
}

AUG_PER_COMMON_CLASS = 3  # Fallback augmentation count

# Undersampling probabilities per class: probability to skip if image contains only that class
UNDERSAMPLE_PROB_PER_CLASS = {
    0: 0.8,  # Strongly undersample majority class
    1: 0.0,  # No undersampling for rare classes
    2: 0.2,
    3: 0.0,
    4: 0.2,
    5: 0.5,
    6: 0.5,
    7: 0.5,
}

MAX_LABELS_PER_IMAGE = 3  # Skip images with more than this many labels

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
    A.Affine(translate_percent=0.05, scale=(0.9, 1.1), rotate=0, p=0.5),
    A.RandomCrop(width=512, height=512, p=0.3),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

aug_with_rotation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RandomBrightnessContrast(p=0.3),
    A.Affine(translate_percent=0.1, scale=(0.8, 1.2), rotate=(-15, 15), p=0.7),
    A.RandomCrop(width=512, height=512, p=0.3),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))


def parse_yolo_label(label_path):
    labels = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            cls_id = int(float(parts[0]))  # Defensive: convert possible float string to int
            bbox = list(map(float, parts[1:5]))
            labels.append((cls_id, bbox))
    return labels


def save_yolo_label(label_path, labels):
    with open(label_path, 'w') as f:
        for cls_id, bbox in labels:
            # Explicitly convert class ID to int to avoid writing floats like "2.0"
            f.write(f"{int(cls_id)} {' '.join(f'{x:.6f}' for x in bbox)}\n")


def augment_image_and_labels(img_path, label_path, output_img_path, output_label_path):
    img = cv2.imread(img_path)
    labels = parse_yolo_label(label_path)
    if not labels:
        return False  # silent skip if empty labels

    class_ids = [cls_id for cls_id, _ in labels]
    use_no_rotation = any(cls in NO_ROTATION_CLASSES for cls in class_ids)
    transform = aug_no_rotation if use_no_rotation else aug_with_rotation

    bboxes = [bbox for _, bbox in labels]
    class_labels = class_ids

    augmented = transform(image=img, bboxes=bboxes, class_labels=class_labels)
    aug_img = augmented['image']
    aug_bboxes = augmented['bboxes']
    aug_class_labels = augmented['class_labels']

    if len(aug_bboxes) == 0:
        return False  # silent skip if augmentation removes all bboxes

    cv2.imwrite(output_img_path, aug_img)
    save_yolo_label(output_label_path, list(zip(aug_class_labels, aug_bboxes)))
    return True


def contains_only_single_class(class_ids):
    # Returns the single class if all labels belong to it, else None
    unique_classes = set(class_ids)
    if len(unique_classes) == 1:
        return unique_classes.pop()
    return None


def process_single_image(img_file, images_dir, labels_dir, output_images_dir, output_labels_dir):
    base_name = os.path.splitext(img_file)[0]
    orig_img_path = os.path.join(images_dir, img_file)
    orig_label_path = os.path.join(labels_dir, base_name + ".txt")

    if not os.path.exists(orig_label_path):
        return  # skip images without label file silently

    labels = parse_yolo_label(orig_label_path)

    # Skip empty label images silently
    if len(labels) == 0:
        return

    # Skip images with too many labels silently
    if len(labels) > MAX_LABELS_PER_IMAGE:
        return

    class_ids = [cls for cls, _ in labels]

    single_class = contains_only_single_class(class_ids)
    if single_class is not None:
        undersample_prob = UNDERSAMPLE_PROB_PER_CLASS.get(single_class, 0)
        if random.random() < undersample_prob:
            return  # Skip due to undersampling majority or other class

    # Decide augmentation count by max augmentation needed among classes present
    num_augs = max([AUG_COUNT_PER_CLASS.get(cls, AUG_PER_COMMON_CLASS) for cls in class_ids])

    # Copy original image and label
    shutil.copy2(orig_img_path, os.path.join(output_images_dir, img_file))
    shutil.copy2(orig_label_path, os.path.join(output_labels_dir, base_name + ".txt"))

    # Augment and save
    for i in range(1, num_augs + 1):
        aug_img_name = f"{base_name}_aug{i}.jpg"
        aug_label_name = f"{base_name}_aug{i}.txt"
        aug_img_path = os.path.join(output_images_dir, aug_img_name)
        aug_label_path = os.path.join(output_labels_dir, aug_label_name)

        success = augment_image_and_labels(orig_img_path, orig_label_path, aug_img_path, aug_label_path)
        if not success:
            pass  # silently skip images that augment to empty labels


def create_balanced_dataset(images_root_dir, labels_root_dir, output_images_dir, output_labels_dir):
    for split in ["train", "val"]:
        images_dir = os.path.join(images_root_dir, split)
        labels_dir = os.path.join(labels_root_dir, split)
        output_images_split_dir = os.path.join(output_images_dir, split)
        output_labels_split_dir = os.path.join(output_labels_dir, split)

        os.makedirs(output_images_split_dir, exist_ok=True)
        os.makedirs(output_labels_split_dir, exist_ok=True)

        image_files = [f for f in os.listdir(images_dir) if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png', '.bmp'}]

        with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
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
            for _ in tqdm(as_completed(futures), total=len(futures), desc=f"Processing {split}"):
                pass


def main():
    original_images_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\images"
    original_labels_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\labels"
    new_dataset_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented"

    output_images_root = os.path.join(new_dataset_root, "images")
    output_labels_root = os.path.join(new_dataset_root, "labels")

    print("Creating balanced dataset with augmentation...")
    create_balanced_dataset(original_images_root, original_labels_root, output_images_root, output_labels_root)

    print("Balanced augmented dataset ready at:", new_dataset_root)


if __name__ == "__main__":
    main()
