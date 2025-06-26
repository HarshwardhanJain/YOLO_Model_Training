import os
import glob
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Define your class mapping here: classes to rename or None to remove
CLASS_MAPPING = {
    "D0w0": None,
    "Block crack": "D40",
    "Repair": "D40",
    "D50": "D43"
}

def parse_xml_for_classes(xml_path, class_mapping=None):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    class_names = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        if class_mapping and cls_name in class_mapping:
            mapped = class_mapping[cls_name]
            if mapped is None:
                continue  # skip removed classes
            else:
                cls_name = mapped
        class_names.append(cls_name)
    return class_names

def build_dataset_list(root_dir, class_mapping=None):
    dataset = []
    countries = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]

    for country in countries:
        train_path = os.path.join(root_dir, country, country, "train")
        annotations_path = os.path.join(train_path, "annotations", "xmls")
        images_path = os.path.join(train_path, "images")

        if not os.path.exists(annotations_path) or not os.path.exists(images_path):
            print(f"Skipping {country}, missing annotations or images folder")
            continue

        xml_files = glob.glob(os.path.join(annotations_path, "*.xml"))

        for xml_file in tqdm(xml_files, desc=f"Processing XMLs for {country}", leave=False):
            filename_no_ext = os.path.splitext(os.path.basename(xml_file))[0]
            img_file = None
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                candidate = os.path.join(images_path, filename_no_ext + ext)
                if os.path.exists(candidate):
                    img_file = candidate
                    break
            if img_file is None:
                continue

            classes = parse_xml_for_classes(xml_file, class_mapping)
            if len(classes) == 0:
                continue  # Skip images that have no valid objects after mapping

            dataset.append({
                "image": img_file,
                "xml": xml_file,
                "classes": classes,
                "has_objects": len(classes) > 0
            })

    return dataset

def check_stratification_possible(strat_keys):
    counts = Counter(strat_keys)
    print("Class distribution for stratification keys:")
    for cls, cnt in counts.items():
        print(f"  {cls}: {cnt}")
    rare_classes = [cls for cls, cnt in counts.items() if cnt < 2]
    if rare_classes:
        print(f"\nWarning: These classes have less than 2 samples (cannot stratify): {rare_classes}")
        return False
    return True

def stratified_split_dataset(dataset, train_ratio=0.8, random_seed=42):
    strat_keys = []
    for item in dataset:
        if not item["has_objects"]:
            strat_keys.append("no_object")
        else:
            strat_keys.append(item["classes"][0])

    if check_stratification_possible(strat_keys):
        train_set, val_set = train_test_split(
            dataset, test_size=1-train_ratio, random_state=random_seed,
            stratify=strat_keys)
    else:
        print("Performing random split instead of stratified due to rare classes.")
        train_set, val_set = train_test_split(
            dataset, test_size=1-train_ratio, random_state=random_seed)
    return train_set, val_set

def copy_and_convert_to_yolo(train_set, val_set, output_dir, class_mapping=None):
    for split in ['train', 'val']:
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)

    all_classes = set()
    for item in train_set + val_set:
        all_classes.update(item["classes"])
    class_list = sorted(all_classes)
    class_to_idx = {cls: idx for idx, cls in enumerate(class_list)}
    print(f"Detected classes and mapping: {class_to_idx}")

    def convert_xml_to_yolo(xml_path, label_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size = root.find('size')
        w = float(size.find('width').text)
        h = float(size.find('height').text)

        yolo_lines = []
        for obj in root.findall('object'):
            cls_name = obj.find('name').text
            if class_mapping and cls_name in class_mapping:
                mapped = class_mapping[cls_name]
                if mapped is None:
                    continue
                else:
                    cls_name = mapped
            if cls_name not in class_to_idx:
                continue
            cls_id = class_to_idx[cls_name]
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)

            x_center = ((xmin + xmax) / 2) / w
            y_center = ((ymin + ymax) / 2) / h
            box_width = (xmax - xmin) / w
            box_height = (ymax - ymin) / h

            yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")

        with open(label_path, 'w') as f:
            f.write("\n".join(yolo_lines))

    print("Copying and converting training data...")
    for item in tqdm(train_set, desc="Train set"):
        img_dst = os.path.join(output_dir, "train", "images", os.path.basename(item["image"]))
        shutil.copy2(item["image"], img_dst)
        label_dst = os.path.join(output_dir, "train", "labels", os.path.splitext(os.path.basename(item["image"]))[0] + ".txt")
        convert_xml_to_yolo(item["xml"], label_dst)

    print("Copying and converting validation data...")
    for item in tqdm(val_set, desc="Validation set"):
        img_dst = os.path.join(output_dir, "val", "images", os.path.basename(item["image"]))
        shutil.copy2(item["image"], img_dst)
        label_dst = os.path.join(output_dir, "val", "labels", os.path.splitext(os.path.basename(item["image"]))[0] + ".txt")
        convert_xml_to_yolo(item["xml"], label_dst)

def main():
    original_dataset_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\21431547\RDD2022_released_through_CRDDC2022\RDD2022"
    output_path = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Dataset"

    print("Building dataset list...")
    dataset = build_dataset_list(original_dataset_root, class_mapping=CLASS_MAPPING)
    print(f"Total dataset images found: {len(dataset)}")

    train_set, val_set = stratified_split_dataset(dataset, train_ratio=0.8, random_seed=42)
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")

    copy_and_convert_to_yolo(train_set, val_set, output_path, class_mapping=CLASS_MAPPING)
    print("Dataset preparation complete.")

if __name__ == "__main__":
    main()
