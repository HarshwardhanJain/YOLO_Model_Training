import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Directories for train and val labels
LABELS_ROOT = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\labels"

# Mapping old class IDs to new ones
CLASS_ID_REMAP = {
    1: 0,  # D01 -> D00
    3: 2,  # D11 -> D10
    7: 6,  # D44 -> D43
}

def remap_label_file(label_path):
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()

        updated_lines = []
        changed = False

        for line in lines:
            parts = line.strip().split()
            if not parts or len(parts) < 5:
                updated_lines.append(line)
                continue

            cls_id = int(float(parts[0]))
            new_cls_id = CLASS_ID_REMAP.get(cls_id, cls_id)  # Remap if exists else keep original

            if new_cls_id != cls_id:
                changed = True

            # Compose new line with remapped class id and original bbox
            new_line = f"{new_cls_id} {' '.join(parts[1:])}\n"
            updated_lines.append(new_line)

        if changed:
            with open(label_path, 'w') as f:
                f.writelines(updated_lines)

        return True
    except Exception as e:
        print(f"Error processing {label_path}: {e}")
        return False

def remap_labels_in_split(split_name):
    labels_dir = os.path.join(LABELS_ROOT, split_name)
    label_files = [os.path.join(labels_dir, f) for f in os.listdir(labels_dir) if f.endswith('.txt')]

    print(f"Remapping labels in '{split_name}' with {len(label_files)} files...")
    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(remap_label_file, label_path) for label_path in label_files]
        for _ in tqdm(as_completed(futures), total=len(futures), desc=f"Processing {split_name}", unit="file"):
            pass

def main():
    for split in ['train', 'val']:
        remap_labels_in_split(split)
    print("Remapping complete.")

if __name__ == "__main__":
    main()
