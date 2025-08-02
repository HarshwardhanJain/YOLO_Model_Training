import os
import glob
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# ←– EDIT THESE to point at your folders and desired thread count
train_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Extended_New_Dataset_Processed\labels\train"
val_dir   = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Extended_New_Dataset_Processed\labels\val"
num_threads = 12

def count_labels_in_file(file_path):
    counter = Counter()
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    counter[class_id] += 1
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return counter

def count_labels(label_dir, num_threads):
    txt_files = glob.glob(os.path.join(label_dir, "**", "*.txt"), recursive=True)
    total = Counter()
    with ThreadPoolExecutor(max_workers=num_threads) as exe:
        for result in tqdm(exe.map(count_labels_in_file, txt_files),
                           total=len(txt_files),
                           desc=f"Counting in {os.path.basename(label_dir)}"):
            total.update(result)
    return total

def print_summary(counter, name):
    print(f"\n--- {name} Label Count Summary ---")
    total_labels = sum(counter.values())
    for class_id in sorted(counter):
        print(f"Class {class_id}: {counter[class_id]}")
    print(f"Total Labels: {total_labels}")

if __name__ == "__main__":
    train_counts = count_labels(train_dir, num_threads)
    val_counts   = count_labels(val_dir,   num_threads)

    print_summary(train_counts, "Train")
    print_summary(val_counts,   "Val")
