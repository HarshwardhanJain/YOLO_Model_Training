import os
import cv2
import subprocess
import platform
import csv
import json
import csv
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm


# ====== PATH CONFIGURATION (edit only here) ======
image_dir        = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Extended_New_Dataset_Processed\images\val"
label_dir_true   = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Extended_New_Dataset_Processed\labels\val"
label_dir_pred   = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO_Val_Results\val_08042025_175030\val\labels"
output_img_dir   = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Review_D40_Visualization\imgs"
os.makedirs(output_img_dir, exist_ok=True)
output_csv       = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Review_D40_Visualization\d40_review_log_final.csv"
progress_file    = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Review_D40_Visualization\d40_review_progress.json"
# =================================================

CLASS_ID_D40 = 3
CLASS_NAMES = ["D00", "D10", "D20", "D40"]
csv_fields = ["image", "action", "from_class", "to_class", "note"]

def draw_boxes(img, boxes, color, label=""):
    h, w = img.shape[:2]
    for box in boxes:
        x_c, y_c, bw, bh = box
        x1 = int((x_c - bw/2) * w)
        y1 = int((y_c - bh/2) * h)
        x2 = int((x_c + bw/2) * w)
        y2 = int((y_c + bh/2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if label:
            cv2.putText(img, label, (x1, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def read_yolo_labels(label_path, class_filter=None):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            if (class_filter is not None) and (cls != class_filter):
                continue
            bbox = list(map(float, parts[1:5]))
            boxes.append(bbox)
    return boxes

def change_class_in_label(label_path, old_class, new_class):
    if not os.path.exists(label_path):
        return 0
    lines = []
    changed_count = 0
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                lines.append(line)
                continue
            cls = int(float(parts[0]))
            if cls == old_class:
                parts[0] = str(new_class)
                changed_count += 1
            lines.append(" ".join(parts))
    with open(label_path, "w") as f:
        for line in lines:
            f.write(line.strip() + "\n")
    return changed_count

def open_label_in_editor(label_path):
    if not os.path.exists(label_path):
        print(f"Label file does not exist: {label_path}")
        return
    try:
        if platform.system() == "Windows":
            os.system(f'notepad "{label_path}"')
        elif platform.system() == "Darwin":
            subprocess.run(["open", label_path])
        else:
            subprocess.run(["gedit", label_path])
    except Exception as e:
        print("Error opening editor:", e)

def load_progress(progress_file, img_files):
    if os.path.exists(progress_file):
        with open(progress_file, "r") as pf:
            state = json.load(pf)
        idx = state.get("current_idx", 0)
        reviewed = state.get("reviewed", [])
        print(f"Resuming from image {idx+1}/{len(img_files)}.")
        return idx, reviewed
    else:
        return 0, []

def save_progress(progress_file, last_image):
    with open(progress_file, "w") as pf:
        json.dump({"last_image": last_image}, pf)

def load_progress(progress_file):
    if os.path.exists(progress_file):
        with open(progress_file, "r") as pf:
            state = json.load(pf)
        return state.get("last_image", None)
    else:
        return None

def load_csv_log(csv_path):
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    else:
        return []

def save_csv_log(csv_path, log):
    with open(csv_path, "w", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["image", "action", "from_class", "to_class", "note"])
        writer.writeheader()
        for row in log:
            writer.writerow(row)

def needs_review(img_file, reviewed_imgs):
    base = os.path.splitext(img_file)[0]
    true_path = os.path.join(label_dir_true, base + ".txt")
    pred_path = os.path.join(label_dir_pred, base + ".txt")
    true_boxes = read_yolo_labels(true_path, class_filter=CLASS_ID_D40)
    pred_boxes = read_yolo_labels(pred_path, class_filter=CLASS_ID_D40)
    if (len(true_boxes) == 0) and (len(pred_boxes) == 0):
        return None  # Skip
    if img_file in reviewed_imgs:
        return None  # Already reviewed
    return img_file

def main():
    # --- Load CSV log and reviewed image names ---
    csv_log = load_csv_log(output_csv)
    reviewed_imgs = set(row["image"] for row in csv_log)

    # --- Build image list for review (parallel, with progress bar) ---
    img_files_all = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    img_files = []

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(needs_review, img_file, reviewed_imgs): img_file for img_file in img_files_all}
        for f in tqdm(futures, total=len(img_files_all), desc="Scanning images"):
            result = f.result()
            if result:
                img_files.append(result)

    # --- Resume from last reviewed image, if any ---
    last_image = load_progress(progress_file)
    if last_image and last_image in img_files:
        idx = img_files.index(last_image) + 1
    else:
        idx = 0

    instructions = "d: delete True, e: edit True, p: previous, u: undo, q: quit, 0-3: change class, s: skip"
    print(f"Key actions: {instructions}")

    undo_stack = []
    reviewed_log = list(csv_log)

    while idx < len(img_files):
        img_file = img_files[idx]
        base = os.path.splitext(img_file)[0]
        img_path = os.path.join(image_dir, img_file)
        true_path = os.path.join(label_dir_true, base + ".txt")
        pred_path = os.path.join(label_dir_pred, base + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            idx += 1
            continue

        true_boxes = read_yolo_labels(true_path, class_filter=CLASS_ID_D40)
        pred_boxes = read_yolo_labels(pred_path, class_filter=CLASS_ID_D40)
        vis = img.copy()
        draw_boxes(vis, true_boxes, (0,255,0), label="True_D40")
        draw_boxes(vis, pred_boxes, (0,0,255), label="Pred_D40")
        out_img_path = os.path.join(output_img_dir, f"{base}_d40_overlay.jpg")
        cv2.imwrite(out_img_path, vis)
        cv2.imshow(f"True (Green) vs Predicted (Red) [{instructions}]", vis)
        key = cv2.waitKey(0)

        log_entry = {
            "image": img_file,
            "action": "",
            "from_class": "3",
            "to_class": "",
            "note": ""
        }

        import copy

        if key == ord('d'):
            # Undo snapshot before deleting
            if os.path.exists(true_path):
                with open(true_path, "r") as f:
                    label_backup = f.read()
                csv_log_snapshot = copy.deepcopy(csv_log)
                reviewed_log_snapshot = copy.deepcopy(reviewed_log)
                undo_stack.append((img_file, label_backup, csv_log_snapshot, reviewed_log_snapshot, idx))

                os.remove(true_path)
                print(f"Deleted True label: {true_path}")
                log_entry.update({"action": "deleted", "note": "True label deleted"})
        elif key == ord('e'):
            # Undo snapshot before editing
            if os.path.exists(true_path):
                with open(true_path, "r") as f:
                    label_backup = f.read()
                csv_log_snapshot = copy.deepcopy(csv_log)
                reviewed_log_snapshot = copy.deepcopy(reviewed_log)
                undo_stack.append((img_file, label_backup, csv_log_snapshot, reviewed_log_snapshot, idx))

                open_label_in_editor(true_path)
                log_entry.update({"action": "edited", "note": "True label opened in editor"})
            else:
                print("Label already deleted, cannot edit.")
                log_entry.update({"action": "skipped", "note": "Label deleted, cannot edit"})
        elif key >= ord('0') and key <= ord('3'):
            # Undo snapshot before changing class
            if os.path.exists(true_path):
                with open(true_path, "r") as f:
                    label_backup = f.read()
                csv_log_snapshot = copy.deepcopy(csv_log)
                reviewed_log_snapshot = copy.deepcopy(reviewed_log)
                undo_stack.append((img_file, label_backup, csv_log_snapshot, reviewed_log_snapshot, idx))

                new_class = key - ord('0')
                changed = change_class_in_label(true_path, CLASS_ID_D40, new_class)
                if changed > 0:
                    print(f"Changed class {CLASS_ID_D40} to {new_class} ({CLASS_NAMES[new_class]}) in: {true_path}")
                    log_entry.update({
                        "action": "changed_class",
                        "to_class": str(new_class),
                        "note": f"Changed {changed} D40 labels to {CLASS_NAMES[new_class]}"
                    })
                else:
                    log_entry.update({
                        "action": "changed_class",
                        "to_class": str(new_class),
                        "note": "No D40 labels found to change"
                    })
            else:
                log_entry.update({"action": "skipped", "note": "Label deleted, cannot change class"})
        elif key == ord('u'):
            # Undo last action
            if undo_stack:
                prev_img_file, prev_label, prev_csv_log, prev_reviewed_log, prev_idx = undo_stack.pop()
                base_undo = os.path.splitext(prev_img_file)[0]
                true_path_undo = os.path.join(label_dir_true, base_undo + ".txt")
                if prev_label is not None:
                    with open(true_path_undo, "w") as f:
                        f.write(prev_label)
                elif os.path.exists(true_path_undo):
                    os.remove(true_path_undo)
                csv_log = prev_csv_log
                reviewed_log = prev_reviewed_log
                idx = prev_idx
                save_csv_log(output_csv, csv_log)
                save_progress(progress_file, prev_img_file)
                print("Undo successful. Restored previous state.")
                continue
            else:
                print("Nothing to undo!")
                continue
        elif key == ord('q'):
            print("Quitting review session.")
            save_csv_log(output_csv, csv_log)
            save_progress(progress_file, img_file)
            break
        elif key == ord('p'):
            if idx > 0:
                idx -= 1
                last_img = img_files[idx+1]
                csv_log = [row for row in csv_log if row["image"] != last_img]
                reviewed_log = [row for row in reviewed_log if row["image"] != last_img]
                save_csv_log(output_csv, csv_log)
                save_progress(progress_file, img_files[idx])
            continue
        else:
            log_entry.update({"action": "skipped", "note": "Skipped image"})

        found_idx = next((i for i, row in enumerate(csv_log) if row["image"] == img_file), None)
        if found_idx is not None:
            csv_log[found_idx] = log_entry
        else:
            csv_log.append(log_entry)

        save_csv_log(output_csv, csv_log)
        save_progress(progress_file, img_file)
        reviewed_log.append(log_entry)

        idx += 1

    cv2.destroyAllWindows()
    print(f"Review session finished. Log saved to: {output_csv}")
    print(f"Progress saved to: {progress_file}")

if __name__ == "__main__":
    main()
