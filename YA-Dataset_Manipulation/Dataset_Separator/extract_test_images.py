import os
import glob
import shutil

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
XML_EXT = '.xml'

def has_annotation(img_path):
    dir_path = os.path.dirname(img_path)
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    xml_path = os.path.join(dir_path.replace('images', os.path.join('annotations', 'xmls')), base_name + XML_EXT)
    return os.path.exists(xml_path)

def extract_test_images(original_root, test_output_root):
    if not os.path.exists(test_output_root):
        os.makedirs(test_output_root)

    countries = [d for d in os.listdir(original_root) if os.path.isdir(os.path.join(original_root, d))]

    total_copied = 0
    for country in countries:
        images_path = os.path.join(original_root, country, country, 'test', 'images')
        if not os.path.exists(images_path):
            print(f"No test images folder for country {country}, skipping.")
            continue

        # Destination folder for this country test images
        dest_folder = os.path.join(test_output_root, country, 'test', 'images')
        os.makedirs(dest_folder, exist_ok=True)

        image_files = []
        for ext in IMAGE_EXTS:
            image_files.extend(glob.glob(os.path.join(images_path, f'*{ext}')))

        for img_path in image_files:
            if not has_annotation(img_path):
                shutil.copy2(img_path, dest_folder)
                total_copied += 1

        print(f"Copied {total_copied} unannotated test images for country {country}.")

    print(f"Total unannotated test images copied: {total_copied}")

def main():
    original_dataset_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\21431547\RDD2022_released_through_CRDDC2022\RDD2022"
    test_folder_output = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\test"

    extract_test_images(original_dataset_root, test_folder_output)

if __name__ == "__main__":
    main()
