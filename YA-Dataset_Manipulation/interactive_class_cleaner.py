import os
import glob
import random
import xml.etree.ElementTree as ET
import cv2
from tqdm import tqdm
import concurrent.futures

def draw_boxes_and_show(img_path, xml_path, target_class):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read image {img_path}")
        return
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []
    for obj in root.findall('object'):
        cls = obj.find('name').text
        if cls == target_class:
            bbox = obj.find('bndbox')
            xmin = int(float(bbox.find('xmin').text))
            ymin = int(float(bbox.find('ymin').text))
            xmax = int(float(bbox.find('xmax').text))
            ymax = int(float(bbox.find('ymax').text))
            boxes.append((xmin, ymin, xmax, ymax))
    for (xmin, ymin, xmax, ymax) in boxes:
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0,255,0), 2)
        cv2.putText(img, target_class, (xmin, ymin-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    window_title = f"Class: {target_class} - {os.path.basename(img_path)}"
    print(f"Displaying image: {window_title}")
    print("Press any key on the image window to continue...")
    cv2.imshow(window_title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def find_image_by_name(dataset_root, base_name):
    exts = ['.jpg', '.jpeg', '.png', '.bmp']
    for root, dirs, files in os.walk(dataset_root):
        for file in files:
            fname, ext = os.path.splitext(file)
            if fname == base_name and ext.lower() in exts:
                return os.path.join(root, file)
    return None

def get_all_xml_files(root_dir, countries):
    xml_files = []
    for country in tqdm(countries, desc="Collecting XML files", unit="country"):
        xml_path = os.path.join(root_dir, country, country, "train", "annotations", "xmls")
        xml_files.extend(glob.glob(os.path.join(xml_path, "*.xml")))
    return xml_files

def scan_classes_from_xml(xml_file):
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        classes = set()
        for obj in root.findall('object'):
            cls = obj.find('name').text
            classes.add(cls)
        return xml_file, classes
    except Exception as e:
        print(f"Error parsing {xml_file}: {e}")
        return xml_file, set()

def main():
    root_dir = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\21431547\RDD2022_released_through_CRDDC2022\RDD2022"
    countries = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]

    xml_files = get_all_xml_files(root_dir, countries)
    print(f"\nFound {len(xml_files)} XML files.")

    class_to_files = {}
    print("Scanning classes in XML files... (parallelized)")

    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
        results = list(tqdm(executor.map(scan_classes_from_xml, xml_files), total=len(xml_files), desc="Parsing XMLs", unit="file"))

    for xml_file, classes in results:
        for cls in classes:
            if cls not in class_to_files:
                class_to_files[cls] = []
            class_to_files[cls].append(xml_file)

    class_list = sorted(class_to_files.keys())
    print("\nClasses found:")
    for i, cls in enumerate(class_list):
        print(f"{i}: {cls} (found in {len(class_to_files[cls])} files)")
    final_class_map = {}
    official_classes = set()
    while True:
        inp = input("\nEnter class index to review or 'q' to quit: ").strip()
        if inp.lower() == 'q':
            break
        if not inp.isdigit() or int(inp) < 0 or int(inp) >= len(class_list):
            print("Invalid input, try again.")
            continue
        idx = int(inp)
        cls = class_list[idx]
        print(f"\nShowing sample image for class '{cls}'")
        sample_files = [random.choice(class_to_files[cls])]
        for xml_file in sample_files:
            filename_no_ext = os.path.splitext(os.path.basename(xml_file))[0]
            annotations_dir = os.path.dirname(os.path.dirname(xml_file))
            dataset_root_for_images = os.path.dirname(annotations_dir)
            possible_img = find_image_by_name(dataset_root_for_images, filename_no_ext)
            if possible_img:
                draw_boxes_and_show(possible_img, xml_file, cls)
            else:
                print(f"Image not found anywhere for XML {xml_file}")
        print("\nOptions for this class:")
        print("  k - keep as is (add to final classes)")
        print("  r - rename to another class")
        print("  d - delete (remove this class from dataset)")
        print("  b - back (skip and go back to class list)")
        action = input("Enter your choice (k/r/d/b): ").strip().lower()
        if action == 'k':
            official_classes.add(cls)
            final_class_map[cls] = cls
        elif action == 'r':
            print("Enter the index of class to rename to (or 'b' to go back):")
            for i2, cls2 in enumerate(class_list):
                print(f"  {i2}: {cls2}")
            while True:
                rename_idx = input("Rename to index: ").strip()
                if rename_idx.lower() == 'b':
                    print("Rename cancelled, going back to main menu.")
                    break
                if rename_idx.isdigit() and int(rename_idx) in range(len(class_list)):
                    final_class_map[cls] = class_list[int(rename_idx)]
                    official_classes.add(class_list[int(rename_idx)])
                    print(f"Class '{cls}' will be renamed to '{class_list[int(rename_idx)]}'")
                    break
                else:
                    print("Invalid index, please try again or enter 'b' to cancel.")
        elif action == 'd':
            final_class_map[cls] = None
            print(f"Class '{cls}' will be removed from dataset.")
        elif action == 'b':
            print(f"Skipping class '{cls}', going back to class list.")
            continue
        else:
            print("Invalid action, skipping.")
    print("\nFinal class mapping:")
    for orig, mapped in final_class_map.items():
        print(f"  {orig} -> {mapped}")

if __name__ == "__main__":
    main()
