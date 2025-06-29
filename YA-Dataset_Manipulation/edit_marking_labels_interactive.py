import os
import cv2
import numpy as np
import json
import shutil
import re

BASE_OUTPUT_ROOT = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\Markings_Split"
FOLDERS = [
    os.path.join(BASE_OUTPUT_ROOT, "small_markings"),
    os.path.join(BASE_OUTPUT_ROOT, "large_markings"),
]

LABELS_SUBFOLDER = "labels"

CLASS_NAMES = [
    "D00", "D01", "D10", "D11", "D20", "D40", "D43", "D44", "D50"  # Add new class D50 if needed
]

MARKING_CLASSES = {6, 7}  # D43=6, D44=7

DATA_DIR = "marking_editor_data"
os.makedirs(DATA_DIR, exist_ok=True)
PROGRESS_FILE = os.path.join(DATA_DIR, "markings_edit_progress.json")
CACHE_FILE = os.path.join(DATA_DIR, "edit_cache.json")
EXPORT_DIR = os.path.join(DATA_DIR, "edited_labels_export")

AUGMENTED_SUFFIX_PATTERN = re.compile(r"(.*)_aug\d+")


def parse_yolo_label(label_path):
    labels = []
    if not os.path.exists(label_path):
        return labels
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            cls_id = int(float(parts[0]))
            bbox = list(map(float, parts[1:5]))
            labels.append((cls_id, bbox))
    return labels


def save_yolo_label(label_path, labels):
    with open(label_path, 'w') as f:
        for cls_id, bbox in labels:
            f.write(f"{cls_id} {' '.join(f'{x:.6f}' for x in bbox)}\n")


def yolo_to_bbox(x_center, y_center, width, height, img_w, img_h):
    x1 = int((x_center - width / 2) * img_w)
    y1 = int((y_center - height / 2) * img_h)
    x2 = int((x_center + width / 2) * img_w)
    y2 = int((y_center + height / 2) * img_h)
    return x1, y1, x2, y2


def draw_image_with_boxes(img_path, labels, temp_indices_to_class, highlight_idx=None, zoom=1.0, max_dim=800):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Cannot read image {img_path}")
        return None, 0, 0

    h, w = img.shape[:2]
    base_scale = min(max_dim / w, max_dim / h, 1)
    scale = base_scale * zoom
    new_w, new_h = int(w * scale), int(h * scale)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    thickness = max(1, int(2 / zoom))
    font_scale = max(0.5, 0.6 / zoom)

    for idx, (cls_id, bbox) in enumerate(labels):
        x1, y1, x2, y2 = yolo_to_bbox(*bbox, w, h)
        x1 = int(x1 * scale)
        y1 = int(y1 * scale)
        x2 = int(x2 * scale)
        y2 = int(y2 * scale)

        color = (0, 255, 0)
        if cls_id in MARKING_CLASSES:
            color = (0, 255, 255)

        if highlight_idx is not None and idx == highlight_idx:
            color = (0, 128, 255)  # Orange highlight

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        label_text = CLASS_NAMES[cls_id]
        if idx in temp_indices_to_class:
            label_text += f" [{temp_indices_to_class[idx]}]"

        cv2.putText(img, label_text, (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

    return img, new_w, new_h


def select_marking_to_edit(temp_indices):
    while True:
        idx_str = input(f"Multiple marking boxes detected. Choose index to edit from {temp_indices}: ")
        if idx_str.isdigit():
            idx = int(idx_str)
            if idx in temp_indices:
                return idx
        print("Invalid index. Try again.")


def print_help():
    print("\nCommands:")
    print(" n - Next image")
    print(" p - Previous image")
    print(" e - Edit marking label")
    print(" E - Edit all markings one-by-one")
    print(" s - Save labels")
    print(" x - Export all edited labels to separate folder")
    print(" + - Zoom in")
    print(" - - Zoom out")
    print(" u - Undo last edit")
    print(" h - Show this help message")
    print(" q - Quit and save progress\n")


def labels_to_serializable(labels):
    return [[cls, bbox] for cls, bbox in labels]


def labels_from_serializable(data):
    return [(int(cls), bbox) for cls, bbox in data]


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)


def get_labels_for_image(label_path, cache):
    if label_path in cache:
        return labels_from_serializable(cache[label_path])
    return parse_yolo_label(label_path)


def export_edited_labels(all_items, cache):
    os.makedirs(EXPORT_DIR, exist_ok=True)
    exported = 0
    for item in all_items:
        label_path = item["label_path"]
        if label_path in cache:
            dst_folder = os.path.join(EXPORT_DIR, item["folder"].split(os.sep)[-1], item["split"], LABELS_SUBFOLDER)
            os.makedirs(dst_folder, exist_ok=True)
            dst_path = os.path.join(dst_folder, item["img_file"].replace(".jpg", ".txt"))
            labels = labels_from_serializable(cache[label_path])
            save_yolo_label(dst_path, labels)
            exported += 1
    print(f"Exported {exported} edited label files to '{EXPORT_DIR}'.")


def find_augmented_variants(label_path):
    """Find all augmented label files sharing the same base name prefix."""
    dir_path = os.path.dirname(label_path)
    base_name = os.path.basename(label_path)
    match = AUGMENTED_SUFFIX_PATTERN.match(base_name)
    if match:
        base_prefix = match.group(1)
    else:
        base_prefix = os.path.splitext(base_name)[0]

    all_files = os.listdir(dir_path)
    augmented_files = [f for f in all_files if f.startswith(base_prefix) and f.endswith('.txt')]
    return [os.path.join(dir_path, f) for f in augmented_files]


def save_to_augmented_variants(label_path, labels, cache):
    """Save labels to base and augmented variants in cache and disk."""
    augmented_files = find_augmented_variants(label_path)
    for file_path in augmented_files:
        cache[file_path] = labels_to_serializable(labels)
        save_yolo_label(file_path, labels)
    print(f"Saved labels to original and {len(augmented_files)-1} augmented variants.")


def main():
    progress = {}
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            progress = json.load(f)

    cache = load_cache()

    all_items = []
    current_folder = None
    current_split = None

    for folder in FOLDERS:
        for split in ["train", "val"]:
            img_folder = os.path.join(folder, split)
            lbl_folder = os.path.join(img_folder, LABELS_SUBFOLDER)
            if not os.path.exists(img_folder) or not os.path.exists(lbl_folder):
                continue

            # List all images but filter originals only (no _aug suffix)
            img_files = [f for f in os.listdir(img_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            original_img_files = [f for f in img_files if not AUGMENTED_SUFFIX_PATTERN.match(f)]

            if (current_folder != folder) or (current_split != split):
                print(f"\nNow browsing folder: {folder} / split: {split}")
                current_folder = folder
                current_split = split

            for img_file in sorted(original_img_files):
                label_path = os.path.join(lbl_folder, os.path.splitext(img_file)[0] + ".txt")
                img_path = os.path.join(img_folder, img_file)
                if os.path.exists(label_path):
                    all_items.append({
                        "img_path": img_path,
                        "label_path": label_path,
                        "folder": folder,
                        "split": split,
                        "img_file": img_file
                    })

    if not all_items:
        print("No original images found in the folders.")
        return

    idx = progress.get("index", 0)
    total = len(all_items)
    zoom = 1.0
    undo_stack = []

    print_help()

    window_name = "Marking Editor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def show_current_image():
        nonlocal idx, zoom
        item = all_items[idx]
        labels = get_labels_for_image(item["label_path"], cache)

        marking_idxs = [i for i, (cls_id, _) in enumerate(labels) if cls_id in MARKING_CLASSES]
        temp_idx_map = {}
        if len(marking_idxs) > 1:
            for i, m_idx in enumerate(marking_idxs, 1):
                temp_idx_map[m_idx] = i
        elif len(marking_idxs) == 1:
            temp_idx_map[marking_idxs[0]] = 1

        img, new_w, new_h = draw_image_with_boxes(item["img_path"], labels, temp_idx_map, zoom=zoom)
        if img is None:
            print(f"Skipping image {item['img_file']} (failed to load).")
            return False

        cv2.imshow(window_name, img)
        cv2.resizeWindow(window_name, new_w, new_h)
        cv2.setWindowTitle(window_name, f"Marking Editor ({idx+1}/{total}) - {item['img_file']}")
        return True

    while True:
        if not show_current_image():
            idx = (idx + 1) % total
            continue

        key = cv2.waitKey(0) & 0xFF

        if key == ord('q'):
            print("Quitting and saving progress and cache...")
            progress["index"] = idx
            with open(PROGRESS_FILE, 'w') as f:
                json.dump(progress, f)
            save_cache(cache)
            break

        elif key == ord('n'):
            idx = (idx + 1) % total

        elif key == ord('p'):
            idx = (idx - 1) % total

        elif key == ord('s'):
            item = all_items[idx]
            labels = get_labels_for_image(item["label_path"], cache)
            if item["label_path"] in cache:
                save_to_augmented_variants(item["label_path"], labels, cache)
            else:
                print("No edits to save for this image.")

        elif key == ord('e') or key == ord('E'):
            item = all_items[idx]
            labels = get_labels_for_image(item["label_path"], cache)

            marking_idxs = [i for i, (cls_id, _) in enumerate(labels) if cls_id in MARKING_CLASSES]

            if not marking_idxs:
                print("No marking boxes (D43/D44) to edit in this image.")
                continue

            temp_idx_map = {}
            if len(marking_idxs) > 1:
                for i, m_idx in enumerate(marking_idxs, 1):
                    temp_idx_map[m_idx] = i
            elif len(marking_idxs) == 1:
                temp_idx_map[marking_idxs[0]] = 1

            to_edit = marking_idxs
            if key == ord('e') and len(marking_idxs) > 1:
                choice = select_marking_to_edit(list(temp_idx_map.values()))
                actual_idx = None
                for k, v in temp_idx_map.items():
                    if v == choice:
                        actual_idx = k
                        break
                to_edit = [actual_idx] if actual_idx is not None else []
            elif key == ord('e'):
                to_edit = [marking_idxs[0]]

            undo_stack.append(list(labels))

            for actual_idx in to_edit:
                if actual_idx is None:
                    continue
                current_cls = labels[actual_idx][0]
                print(f"Current class for marking box: {CLASS_NAMES[current_cls]} ({current_cls})")

                print("Enter new class id or name, or 'k' to keep current:")
                for i, cname in enumerate(CLASS_NAMES):
                    print(f"  {i}: {cname}")
                user_input = input("New class ID/name or 'k': ").strip().lower()

                if user_input == 'k':
                    print("Keeping current class.")
                elif user_input.isdigit() and int(user_input) in range(len(CLASS_NAMES)):
                    new_cls = int(user_input)
                    labels[actual_idx] = (new_cls, labels[actual_idx][1])
                    print(f"Class updated to {CLASS_NAMES[new_cls]} ({new_cls})")
                elif user_input.upper() in CLASS_NAMES:
                    new_cls = CLASS_NAMES.index(user_input.upper())
                    labels[actual_idx] = (new_cls, labels[actual_idx][1])
                    print(f"Class updated to {CLASS_NAMES[new_cls]} ({new_cls})")
                else:
                    print("Invalid input. No changes made.")

            cache[item["label_path"]] = labels_to_serializable(labels)

        elif key == ord('+'):
            zoom = min(3.0, zoom + 0.25)
            print(f"Zoom: {zoom:.2f}x")
            show_current_image()

        elif key == ord('-'):
            zoom = max(0.25, zoom - 0.25)
            print(f"Zoom: {zoom:.2f}x")
            show_current_image()

        elif key == ord('h'):
            print_help()

        elif key == ord('u'):
            if undo_stack:
                labels = undo_stack.pop()
                cache[item["label_path"]] = labels_to_serializable(labels)
                print("Undid last edit in cache.")
            else:
                print("Nothing to undo.")

        elif key == ord('x'):
            export_edited_labels(all_items, cache)

        else:
            print("Unknown key. Use 'n', 'p', 'e', 'E', 's', 'x', '+', '-', 'u', 'h', or 'q'.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
