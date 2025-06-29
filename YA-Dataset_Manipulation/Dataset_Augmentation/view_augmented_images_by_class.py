import os
import cv2
import random
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

IMAGES_ROOT = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\images\train"
LABELS_ROOT = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\labels\train"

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

def parse_yolo_label(label_path):
    classes = set()
    bboxes = []
    if not os.path.exists(label_path):
        return classes, bboxes
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            cls_id = int(float(parts[0]))
            bbox = list(map(float, parts[1:5]))
            classes.add(cls_id)
            bboxes.append((cls_id, bbox))
    return classes, bboxes

def process_label_file(fname):
    label_path = os.path.join(LABELS_ROOT, fname)
    classes, _ = parse_yolo_label(label_path)
    img_name = fname[:-4] + '.jpg'
    img_path = os.path.join(IMAGES_ROOT, img_name)
    return (img_path, classes) if os.path.exists(img_path) else None

def build_class_image_map():
    print("Building class-to-image map. Please wait...")
    class_to_images = {i: [] for i in range(len(CLASS_NAMES))}
    label_files = [f for f in os.listdir(LABELS_ROOT) if f.endswith('.txt')]

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_label_file, fname) for fname in label_files]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Scanning labels", unit="file"):
            result = future.result()
            if result is not None:
                img_path, classes = result
                for cls_id in classes:
                    if cls_id in class_to_images:
                        class_to_images[cls_id].append(img_path)

    print("\nMapping complete.\n")
    return class_to_images

def yolo_to_bbox(x_center, y_center, width, height, img_w, img_h):
    x1 = int((x_center - width / 2) * img_w)
    y1 = int((y_center - height / 2) * img_h)
    x2 = int((x_center + width / 2) * img_w)
    y2 = int((y_center + height / 2) * img_h)
    return x1, y1, x2, y2

def show_image(image_path, max_dim=640):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load image: {image_path}")
        return
    
    h, w = img.shape[:2]

    scale = min(max_dim / w, max_dim / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = 255 * np.ones((max_dim, max_dim, 3), dtype=np.uint8)

    x_offset = (max_dim - new_w) // 2
    y_offset = (max_dim - new_h) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_img

    base_name = os.path.splitext(os.path.basename(image_path))[0]
    label_path = os.path.join(LABELS_ROOT, base_name + '.txt')
    
    if os.path.exists(label_path):
        _, bboxes = parse_yolo_label(label_path)
        for cls_id, bbox in bboxes:
            x1, y1, x2, y2 = yolo_to_bbox(bbox[0], bbox[1], bbox[2], bbox[3], w, h)

            x1 = int(x1 * scale) + x_offset
            y1 = int(y1 * scale) + y_offset
            x2 = int(x2 * scale) + x_offset
            y2 = int(y2 * scale) + y_offset

            color = (0, 255, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, CLASS_NAMES[cls_id], (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow(f"Viewing: {os.path.basename(image_path)}", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    class_to_images = build_class_image_map()

    print("Class IDs, Names and Image Counts:")
    for cls_id in range(len(CLASS_NAMES)):
        count = len(class_to_images.get(cls_id, []))
        print(f"{cls_id}: {CLASS_NAMES[cls_id]} - {count} images")

    print("\nType 'r' to show a random image from the entire dataset.")
    print("Type 'q' to quit.")

    all_images = [os.path.join(IMAGES_ROOT, f) for f in os.listdir(IMAGES_ROOT)
                  if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png'}]

    while True:
        user_input = input("Enter class ID (0-7), 'r' for random, or 'q' to quit: ").strip().lower()
        if user_input == 'q':
            break
        elif user_input == 'r':
            if not all_images:
                print("No images found in dataset.")
                continue
            img_path = random.choice(all_images)
            print(f"Showing random image: {os.path.basename(img_path)}")
            show_image(img_path)
        elif user_input.isdigit():
            class_id = int(user_input)
            if class_id < 0 or class_id >= len(CLASS_NAMES):
                print("Invalid class ID. Try again.")
                continue
            images_for_class = class_to_images.get(class_id, [])
            if not images_for_class:
                print(f"No images found with class {class_id} ({CLASS_NAMES[class_id]}).")
                continue
            img_path = random.choice(images_for_class)
            print(f"Showing image with class {class_id} ({CLASS_NAMES[class_id]}): {os.path.basename(img_path)}")
            show_image(img_path)
        else:
            print("Invalid input. Try again.")

if __name__ == "__main__":
    main()
