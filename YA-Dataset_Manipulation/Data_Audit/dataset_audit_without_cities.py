import os
from collections import Counter
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def audit_single_label(label_path):
    class_counts = Counter()
    if not os.path.exists(label_path):
        return None, None  # No label file
    try:
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_counts[parts[0]] += 1
        return class_counts, True  # Has annotation
    except Exception:
        return None, None

def audit_yolo_flat(images_dir, labels_dir, split_name):
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    total_images = len(image_files)

    class_counter = Counter()
    images_with_ann = 0
    images_without_ann = 0
    missing = []

    print(f"Auditing {split_name} dataset with {total_images} images...")

    with ThreadPoolExecutor() as executor:
        futures = {}
        for img_file in image_files:
            base = os.path.splitext(img_file)[0]
            label_file = base + ".txt"
            label_path = os.path.join(labels_dir, label_file)
            futures[executor.submit(audit_single_label, label_path)] = img_file

        for future in tqdm(as_completed(futures), total=total_images, desc=f"Processing {split_name} images", unit="image"):
            img_file = futures[future]
            class_counts, has_ann = future.result()
            if has_ann:
                images_with_ann += 1
                class_counter.update(class_counts)
            else:
                images_without_ann += 1
                missing.append(img_file)

    print(f"\n{'='*60}")
    print(f"YOLO Dataset Audit - {split_name.upper()}")
    print(f"{'-'*60}")
    print(f"Images found             : {total_images}")
    print(f"Images with labels       : {images_with_ann}")
    print(f"Images missing labels    : {images_without_ann}")
    print(f"{'-'*60}")
    print("Class Distribution (class_id: count):")
    if class_counter:
        for cls, cnt in sorted(class_counter.items(), key=lambda x: int(float(x[0]))):
            print(f"  {cls}: {cnt}")
    else:
        print("  [No classes found]")
    if missing:
        print(f"\nSample images missing labels ({min(5, len(missing))} shown):")
        for f in missing[:5]:
            print(f"  {f}")
    print("="*60)


# Example usage:
train_images = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\images\train"
train_labels = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\labels\train"
# train_images = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\images\train"
# train_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\labels\train"
audit_yolo_flat(train_images, train_labels, "train")

val_images = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\images\val"
val_labels = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\labels\val"
# val_images = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\images\val"
# val_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset\labels\val"
audit_yolo_flat(val_images, val_labels, "val")
