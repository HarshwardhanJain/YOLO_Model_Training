import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def clean_single_file(fpath):
    lines = []
    changed = False
    with open(fpath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                class_id = str(int(float(parts[0])))
            except Exception:
                class_id = parts[0]  # fallback, should not happen
            if class_id != parts[0]:
                changed = True
            new_line = " ".join([class_id] + parts[1:])
            lines.append(new_line)
    if changed:
        with open(fpath, 'w') as f:
            for l in lines:
                f.write(l + "\n")
    return fpath  # Return filename optionally for progress display

def clean_yolo_labels(labels_dir, max_workers=8):
    print(f"Cleaning label class IDs in: {labels_dir}")
    all_files = []
    for root, _, files in os.walk(labels_dir):
        for fname in files:
            if fname.endswith(".txt"):
                all_files.append(os.path.join(root, fname))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(clean_single_file, fpath) for fpath in all_files]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Cleaning labels", unit="file"):
            pass
    print("Done.")

# Example usage:
train_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\labels\train"
val_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\labels\val"
clean_yolo_labels(train_labels)
clean_yolo_labels(val_labels)
