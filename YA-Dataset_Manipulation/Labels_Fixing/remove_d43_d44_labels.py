import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

YOLO_IMAGE_EXTS = (".jpg", ".jpeg", ".png")
REMOVE_CLASS_IDS = {"4", "5"}  # e.g. D43 = 4, D44 = 5
NUM_WORKERS = os.cpu_count()

def get_stems(dir_path, exts):
    return set(os.path.splitext(f)[0] for f in os.listdir(dir_path) if os.path.splitext(f)[1].lower() in exts)

def get_label_path(images_dir, labels_dir, stem):
    return os.path.join(labels_dir, stem + ".txt")

def get_image_path(images_dir, stem):
    for ext in YOLO_IMAGE_EXTS:
        img_path = os.path.join(images_dir, stem + ext)
        if os.path.exists(img_path):
            return img_path
    return None

def clean_label_file(label_path):
    before = Counter()
    after = Counter()
    try:
        with open(label_path, "r") as f:
            lines = f.readlines()
        before.update(line.strip().split()[0] for line in lines if line.strip())
        retained = [line for line in lines if line.strip() and line.strip().split()[0] not in REMOVE_CLASS_IDS]
        if retained:
            with open(label_path, "w") as f:
                f.writelines(retained)
            after.update(line.strip().split()[0] for line in retained if line.strip())
            return ("retained", before, after)
        else:
            os.remove(label_path)
            return ("deleted", before, after)
    except Exception as e:
        return ("error", Counter(), Counter())

def process_split(images_dir, labels_dir, split):
    images_split_dir = os.path.join(images_dir, split)
    labels_split_dir = os.path.join(labels_dir, split)
    print(f"\n[{split.upper()}]")

    images = get_stems(images_split_dir, YOLO_IMAGE_EXTS)
    labels = get_stems(labels_split_dir, [".txt"])

    # Remove images without labels
    images_without_label = images - labels
    print(f"Images with NO label: {len(images_without_label)}")
    for stem in tqdm(images_without_label, desc="Deleting unpaired images"):
        img_path = get_image_path(images_split_dir, stem)
        if img_path and os.path.exists(img_path):
            os.remove(img_path)

    # Clean and process label files (remove unwanted classes; delete files with no valid classes)
    before_counts, after_counts = Counter(), Counter()
    def process(stem):
        label_path = os.path.join(labels_split_dir, stem + ".txt")
        img_path = get_image_path(images_split_dir, stem)
        result, before, after = clean_label_file(label_path)
        before_counts.update(before)
        after_counts.update(after)
        # If label file deleted (i.e., now has no valid classes), also remove image if it exists
        if result == "deleted" and img_path and os.path.exists(img_path):
            os.remove(img_path)
        return result

    print("Cleaning label files and removing unwanted classes...")
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        list(tqdm(executor.map(process, labels), total=len(labels), desc="Processing label files"))

    # Final stats
    return len(images_without_label), before_counts, after_counts

if __name__ == "__main__":
    images_root = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\images"
    labels_root = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\labels"

    total_deleted = 0
    agg_before = Counter()
    agg_after = Counter()

    for split in ["train", "val"]:
        deleted, before, after = process_split(images_root, labels_root, split)
        total_deleted += deleted
        agg_before.update(before)
        agg_after.update(after)

    print("\n=== AGGREGATE SUMMARY ===")
    print(f"Total images deleted due to missing label: {total_deleted}")
    print("\nClass distribution BEFORE deletion/cleaning:")
    for cls, count in sorted(agg_before.items(), key=lambda x: int(x[0])):
        print(f"  Class {cls}: {count}")
    print("\nClass distribution AFTER deletion/cleaning:")
    for cls, count in sorted(agg_after.items(), key=lambda x: int(x[0])):
        print(f"  Class {cls}: {count}")
