import os
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
XML_EXT = '.xml'
YOLO_EXT = '.txt'

def parse_xml_classes(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        return [obj.find('name').text for obj in root.findall('object')]
    except Exception:
        return []

def parse_yolo_classes(txt_path):
    try:
        classes = []
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    classes.append(parts[0])  # class id as string
        return classes
    except Exception:
        return []

def find_annotation_for_image(img_path):
    dir_path = os.path.dirname(img_path)
    base_name = os.path.splitext(os.path.basename(img_path))[0]

    xml_path = os.path.join(dir_path.replace('images', os.path.join('annotations', 'xmls')), base_name + XML_EXT)
    if os.path.exists(xml_path):
        return xml_path, 'xml'

    txt_path = os.path.join(dir_path.replace('images', 'labels'), base_name + YOLO_EXT)
    if os.path.exists(txt_path):
        return txt_path, 'yolo'

    return None, None

def count_images_and_annotations(root_dir):
    total_images = 0
    total_annotations = 0
    images_with_ann = 0
    images_without_ann = 0
    missing_annotation_files = []
    class_counter = Counter()
    subfolder_summary = defaultdict(lambda: {'images':0, 'with_ann':0, 'without_ann':0})

    for dirpath, _, filenames in os.walk(root_dir):
        image_files = [f for f in filenames if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        total_images += len(image_files)

        # Determine subfolder relative path
        rel_path = os.path.relpath(dirpath, root_dir).split(os.sep)[0]  # top-level folder

        subfolder_summary[rel_path]['images'] += len(image_files)

        for img_file in image_files:
            img_full_path = os.path.join(dirpath, img_file)
            ann_path, ann_type = find_annotation_for_image(img_full_path)
            if ann_path:
                images_with_ann += 1
                total_annotations += 1
                subfolder_summary[rel_path]['with_ann'] += 1

                # Count classes
                if ann_type == 'xml':
                    classes = parse_xml_classes(ann_path)
                else:
                    classes = parse_yolo_classes(ann_path)
                class_counter.update(classes)
            else:
                images_without_ann += 1
                subfolder_summary[rel_path]['without_ann'] += 1
                missing_annotation_files.append(img_full_path)

    print(f"Total images found: {total_images}")
    print(f"Total annotation files found: {total_annotations}")
    print(f"Images with matching annotations: {images_with_ann}")
    print(f"Images WITHOUT matching annotations: {images_without_ann}")
    print(f"Unique classes found: {len(class_counter)}")
    print("Class distribution (object counts):")
    for cls, cnt in class_counter.most_common():
        print(f"  Class '{cls}': {cnt} objects")

    print("\nSummary by top-level subfolder:")
    for subf, counts in subfolder_summary.items():
        print(f"  {subf}: Images={counts['images']}, With_Annotations={counts['with_ann']}, Without_Annotations={counts['without_ann']}")

    if missing_annotation_files:
        print("\nSample images missing annotations (up to 10):")
        for f in missing_annotation_files[:10]:
            print(f"  {f}")

def main():
    dataset_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\21431547\RDD2022_released_through_CRDDC2022\RDD2022"
    print(f"Auditing dataset at: {dataset_root}")
    count_images_and_annotations(dataset_root)

if __name__ == "__main__":
    main()
