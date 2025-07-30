import os
from collections import Counter
import sys
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

image_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\All Potholes\images"
txt_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\All Potholes\labels"

image_files = [f for f in os.listdir(image_dir) if os.path.isfile(os.path.join(image_dir, f))]
if not all(f.lower().endswith(".jpg") for f in image_files):
    wrong_images = [f for f in image_files if not f.lower().endswith(".jpg")]
    print("ERROR: The following files in the image directory are not .jpg:")
    for f in wrong_images:
        print(" ", f)
    sys.exit(1)

txt_files = [f for f in os.listdir(txt_dir) if os.path.isfile(os.path.join(txt_dir, f))]
if not all(f.lower().endswith(".txt") for f in txt_files):
    wrong_txts = [f for f in txt_files if not f.lower().endswith(".txt")]
    print("ERROR: The following files in the label directory are not .txt:")
    for f in wrong_txts:
        print(" ", f)
    sys.exit(1)

image_basenames = set(os.path.splitext(f)[0] for f in image_files)
txt_basenames = set(os.path.splitext(f)[0] for f in txt_files)
missing_txt = sorted(image_basenames - txt_basenames)
missing_img = sorted(txt_basenames - image_basenames)

def count_labels(txtfile):
    c = Counter()
    path = os.path.join(txt_dir, txtfile)
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                if parts:
                    c[parts[0]] += 1
    return c

label_counter = Counter()
with ThreadPoolExecutor() as executor:
    results = list(tqdm(executor.map(count_labels, txt_files), total=len(txt_files), desc="Counting labels"))
    for res in results:
        label_counter.update(res)

print("Label Counts:")
for label, count in sorted(label_counter.items(), key=lambda x: int(x[0])):
    print(f"  Label {label}: {count}")

print("\nImages without corresponding TXT:")
if missing_txt:
    for f in missing_txt:
        print(" ", f + ".jpg")
else:
    print(" 0")

print("\nTXTs without corresponding image:")
if missing_img:
    for f in missing_img:
        print(" ", f + ".txt")
else:
    print(" 0")

# Label renaming prompt
response = input("\nDo you want to rename labels in all .txt files? (y/n): ").strip().lower()
if response == "y":
    old_label = input("Enter the old label (e.g. 0): ").strip()
    new_label = input("Enter the new label (e.g. 1): ").strip()
    def relabel_file(txtfile):
        path = os.path.join(txt_dir, txtfile)
        lines = []
        changed = False
        with open(path, "r") as f:
            for line in f:
                if line.strip():
                    parts = line.strip().split()
                    if parts and parts[0] == old_label:
                        parts[0] = new_label
                        changed = True
                    lines.append(" ".join(parts))
        if changed:
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
    with ThreadPoolExecutor() as executor:
        list(tqdm(executor.map(relabel_file, txt_files), total=len(txt_files), desc=f"Renaming {old_label} to {new_label}"))
    print("Label renaming completed.")
