import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ==== CONFIG SECTION ====
# PARENT_LABEL_PATH = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\labels"
PARENT_LABEL_PATH = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\New_Split_Augmented\New_Split_Augmented\labels"
# BACKUP_FOLDER_PATH = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\backup_2024_07_01"
BACKUP_FOLDER_PATH = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\backup_2024_07_01"
DEFAULT_CLASS_MAP = {1: 0, 3: 2}
THREADS = 8
SPLITS = ["train", "val"]

# ==== DO NOT EDIT BELOW ====

def prompt_overwrite(path):
    print(f"\n[INFO] Backup path '{path}' already exists.")
    choice = input("Overwrite? (y/n): ").strip().lower()
    return choice == 'y'

def backup_labels(src, backup):
    if os.path.exists(backup):
        if not prompt_overwrite(backup):
            print("Backup aborted.")
            return False
        shutil.rmtree(backup)
    total_files = []
    for root, dirs, files in os.walk(src):
        for file in files:
            total_files.append(os.path.join(root, file))
    if not total_files:
        print("No files to backup.")
        return False
    os.makedirs(backup, exist_ok=True)
    with tqdm(total=len(total_files), desc="Backing up") as pbar:
        for root, dirs, files in os.walk(src):
            rel_root = os.path.relpath(root, src)
            backup_root = os.path.join(backup, rel_root) if rel_root != '.' else backup
            os.makedirs(backup_root, exist_ok=True)
            for file in files:
                src_file = os.path.join(root, file)
                dst_file = os.path.join(backup_root, file)
                shutil.copy2(src_file, dst_file)
                pbar.update(1)
    print(f"Backup created at: {backup}")
    return True

def restore_labels(src, backup):
    if not os.path.exists(backup):
        print("Backup not found. Restore failed.")
        return
    if os.path.exists(src):
        shutil.rmtree(src)
    total_files = []
    for root, dirs, files in os.walk(backup):
        for file in files:
            total_files.append(os.path.join(root, file))
    if not total_files:
        print("No files to restore.")
        return
    os.makedirs(src, exist_ok=True)
    with tqdm(total=len(total_files), desc="Restoring") as pbar:
        for root, dirs, files in os.walk(backup):
            rel_root = os.path.relpath(root, backup)
            src_root = os.path.join(src, rel_root) if rel_root != '.' else src
            os.makedirs(src_root, exist_ok=True)
            for file in files:
                backup_file = os.path.join(root, file)
                dst_file = os.path.join(src_root, file)
                shutil.copy2(backup_file, dst_file)
                pbar.update(1)
    print(f"Restored from backup: {backup}")

def process_label_file(file_path, class_map, dry_run=False):
    changed = False
    new_lines = []
    original_classes = set()
    new_classes = set()
    try:
        with open(file_path, "r") as f:
            lines = f.readlines()
        for line in lines:
            if not line.strip():
                continue
            parts = line.strip().split()
            try:
                old_class = int(parts[0])
            except Exception:
                return (os.path.basename(file_path), False, None, None, "Non-integer class ID")
            original_classes.add(old_class)
            if old_class in class_map:
                parts[0] = str(class_map[old_class])
                changed = True
                new_classes.add(class_map[old_class])
            else:
                new_classes.add(old_class)
            new_lines.append(" ".join(parts) + "\n")
        if changed and not dry_run:
            with open(file_path, "w") as f:
                f.writelines(new_lines)
        return (os.path.basename(file_path), changed, original_classes, new_classes, None)
    except Exception as e:
        return (os.path.basename(file_path), False, None, None, str(e))

def get_label_files(label_dir):
    return [os.path.join(label_dir, f)
            for f in os.listdir(label_dir)
            if f.endswith(".txt") and os.path.isfile(os.path.join(label_dir, f))]

def batch_rename_labels(label_files, class_map, dry_run=False, max_workers=8):
    changed_count = 0
    error_log = []
    remap_stats = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor, tqdm(total=len(label_files), desc="Renaming labels") as pbar:
        futures = [executor.submit(process_label_file, file_path, class_map, dry_run) for file_path in label_files]
        for fut in as_completed(futures):
            fname, changed, orig_cls, new_cls, err = fut.result()
            if changed:
                changed_count += 1
            if err:
                error_log.append((fname, err))
            if orig_cls and new_cls:
                for oc in orig_cls:
                    if oc not in remap_stats:
                        remap_stats[oc] = {'changed': 0, 'unchanged': 0}
                    if oc in class_map:
                        remap_stats[oc]['changed'] += 1
                    else:
                        remap_stats[oc]['unchanged'] += 1
            pbar.update(1)
    return changed_count, error_log, remap_stats

def print_summary(split, num_files, changed_count, error_log, remap_stats, class_map):
    print(f"\nSummary for '{split}':")
    print(f"Files processed: {num_files}")
    print(f"Files changed  : {changed_count}")
    print(f"Class map      : {class_map}")
    print("Remap details per class:")
    for oc in sorted(remap_stats):
        v = remap_stats[oc]
        print(f"  Class {oc}: changed in {v['changed']} files, unchanged in {v['unchanged']} files")
    if error_log:
        print("\nErrors:")
        for fname, err in error_log:
            print(f"  {fname}: {err}")
    else:
        print("No file errors encountered.")

def scan_classes(label_dirs):
    classes = set()
    files_all = []
    for label_dir in label_dirs:
        files_all += get_label_files(label_dir)
    if not files_all:
        return []
    with tqdm(total=len(files_all), desc="Scanning classes") as pbar:
        for file in files_all:
            try:
                with open(file, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            try:
                                classes.add(int(parts[0]))
                            except Exception:
                                continue
            except Exception:
                continue
            pbar.update(1)
    return sorted(classes)

def input_class_map(default_map, label_dirs):
    print("\nScanning all label files for unique class IDs...")
    unique_classes = scan_classes(label_dirs)
    if not unique_classes:
        print("No classes found in selected split(s).")
        return default_map
    print(f"Found class IDs: {unique_classes}")
    print("For each class, enter a new class ID to map it to, or just press Enter to keep unchanged.")
    class_map = {}
    for cls in unique_classes:
        while True:
            val = input(f"Class {cls} → ").strip()
            if not val:
                break  # skip/no change
            try:
                new_cls = int(val)
                class_map[cls] = new_cls
                break
            except ValueError:
                print("Please enter an integer class ID or leave blank to skip.")
    if not class_map:
        print(f"No mappings given. Using default: {default_map}")
        return default_map
    print(f"Using mapping: {class_map}")
    return class_map

def choose_splits():
    avail = []
    for split in SPLITS:
        folder = os.path.join(PARENT_LABEL_PATH, split)
        if os.path.isdir(folder):
            avail.append(split)
    if not avail:
        print("No label folders found in parent path.")
        exit(1)
    print("\nAvailable splits found: " + ", ".join(avail))
    print("Which do you want to process?")
    print("  1. train")
    print("  2. val")
    print("  3. both")
    while True:
        choice = input("Select (1/2/3): ").strip()
        if choice == '1': return ['train']
        if choice == '2': return ['val']
        if choice == '3': return avail

def menu():
    print("\n=== YOLO Label Class Renamer ===")
    print(f"Parent label path: {PARENT_LABEL_PATH}")
    print(f"Backup path     : {BACKUP_FOLDER_PATH}")
    print("1. Rename class labels")
    print("2. Restore original labels from backup")
    print("3. Exit")
    while True:
        choice = input("Select an option: ").strip()
        if choice in ['1', '2', '3']:
            return choice

def main():
    if not os.path.isdir(PARENT_LABEL_PATH):
        print("Provided PARENT_LABEL_PATH is not a folder.")
        return

    while True:
        choice = menu()
        if choice == '1':
            splits = choose_splits()
            label_dirs = [os.path.join(PARENT_LABEL_PATH, split) for split in splits]
            class_map = input_class_map(DEFAULT_CLASS_MAP, label_dirs)
            backup_path = BACKUP_FOLDER_PATH
            print("[INFO] Creating backup before changes...")
            if not backup_labels(PARENT_LABEL_PATH, backup_path):
                continue
            for split in splits:
                folder = os.path.join(PARENT_LABEL_PATH, split)
                label_files = get_label_files(folder)
                changed_count, error_log, remap_stats = batch_rename_labels(
                    label_files, class_map, dry_run=False, max_workers=THREADS)
                print_summary(split, len(label_files), changed_count, error_log, remap_stats, class_map)
        elif choice == '2':
            backup_path = BACKUP_FOLDER_PATH
            restore_labels(PARENT_LABEL_PATH, backup_path)
        else:
            print("Goodbye.")
            break

if __name__ == '__main__':
    main()
