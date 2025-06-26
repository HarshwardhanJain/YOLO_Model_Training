import os
from collections import Counter

def audit_yolo_flat(images_dir, labels_dir, split_name):
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    total_images = len(image_files)
    images_with_ann = 0
    images_without_ann = 0
    class_counter = Counter()
    missing = []

    for img_file in image_files:
        base = os.path.splitext(img_file)[0]
        label_file = base + ".txt"
        label_path = os.path.join(labels_dir, label_file)
        if os.path.exists(label_path):
            images_with_ann += 1
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_counter[parts[0]] += 1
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
train_images = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\train\images"
train_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\train\labels"
audit_yolo_flat(train_images, train_labels, "train")

val_images = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\val\images"
val_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\val\labels"
audit_yolo_flat(val_images, val_labels, "val")
