import os
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import csv

# Merging: D01->D00 (1->0), D11->D10 (3->2)
MERGE_MAP = {1: 0, 3: 2}
CLASS_NAMES = ["D00", "D01", "D10", "D11", "D20", "D40", "D43", "D44"]

# Update this to your absolute log save location!
LOG_PATH = r"D:\Seminar Research - Sem 6th\YOLO\YA-Dataset_Manipulation\Labels_Fixing\label_changes_log.csv"

def process_label(label_path, merge_map):
    changed = False
    original_lines = []
    new_lines = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts or len(parts) < 5:
                continue
            orig_cls = int(parts[0])
            new_cls = merge_map.get(orig_cls, orig_cls)
            if new_cls != orig_cls:
                changed = True
            original_lines.append((orig_cls, line.strip()))
            new_line = f"{new_cls} {' '.join(parts[1:])}"
            new_lines.append((orig_cls, new_cls, new_line))
    if changed:
        with open(label_path, 'w') as f:
            for _, _, line in new_lines:
                f.write(line + "\n")
        return label_path, original_lines, new_lines
    return None

def find_all_label_files(root_dir):
    label_files = []
    for dirpath, _, files in os.walk(root_dir):
        for f in files:
            if f.endswith('.txt'):
                label_files.append(os.path.join(dirpath, f))
    return label_files

def merge_labels(label_root):
    label_files = find_all_label_files(label_root)
    log_entries = []
    print("Merging label classes...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_label, path, MERGE_MAP): path for path in label_files}
        for f in tqdm(as_completed(futures), total=len(futures), desc="Merging labels"):
            result = f.result()
            if result:
                label_path, original_lines, new_lines = result
                for orig, new_cls, new_line in new_lines:
                    if orig != new_cls:
                        log_entries.append([
                            os.path.relpath(label_path, label_root),
                            orig,
                            CLASS_NAMES[orig],
                            new_cls,
                            CLASS_NAMES[new_cls],
                            new_line
                        ])
    # Save the CSV log of all changes
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "original_class_id", "original_class", "new_class_id", "new_class", "new_label_line"])
        for row in log_entries:
            writer.writerow(row)
    print(f"\nDone! {len(log_entries)} label edits were made and logged in: {LOG_PATH}")

def revert_labels(label_root):
    if not os.path.exists(LOG_PATH):
        print("No label_changes_log.csv found! Cannot revert.")
        return

    # Build a mapping from file -> list of (original_class_id, new_label_line)
    revert_map = {}
    with open(LOG_PATH, newline='', encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_path = row["file"]
            orig_class_id = int(row["original_class_id"])
            new_label_line = row["new_label_line"]
            if rel_path not in revert_map:
                revert_map[rel_path] = []
            revert_map[rel_path].append((orig_class_id, new_label_line))

    print("Reverting labels from log...")
    def revert_file(rel_path, changes):
        label_path = os.path.join(label_root, rel_path)
        if not os.path.exists(label_path):
            return 0
        with open(label_path, "r") as f:
            lines = [line.strip() for line in f.readlines()]
        reverted = 0
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts or len(parts) < 5:
                new_lines.append(line)
                continue
            current_cls = int(parts[0])
            # Find a revert for this line if it matches the new label line
            found = False
            for orig_cls, log_new_line in changes:
                # Compare current line after class (i.e., box values) to log_new_line
                if " ".join(parts[1:]) == " ".join(log_new_line.split()[1:]):
                    # revert to original class
                    new_lines.append(f"{orig_cls} {' '.join(parts[1:])}")
                    reverted += 1
                    found = True
                    break
            if not found:
                new_lines.append(line)
        with open(label_path, "w") as f:
            for line in new_lines:
                f.write(line + "\n")
        return reverted

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = []
        for rel_path, changes in revert_map.items():
            futures.append(executor.submit(revert_file, rel_path, changes))
        total_reverted = 0
        for f in tqdm(as_completed(futures), total=len(futures), desc="Reverting labels"):
            total_reverted += f.result()

    print(f"\nReverted {total_reverted} label lines from log file.")

def main():
    label_root = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\labels"
    print("Options:\n 1. Merge labels (D01->D00, D11->D10)\n 2. Revert label changes")
    option = input("Enter 1 for merge, 2 for revert: ").strip()
    if option == "1":
        merge_labels(label_root)
    elif option == "2":
        revert_labels(label_root)
    else:
        print("Invalid option.")

if __name__ == "__main__":
    main()
