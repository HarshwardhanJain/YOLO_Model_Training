import os

def clean_yolo_labels(labels_dir):
    print(f"Cleaning label class IDs in: {labels_dir}")
    for root, _, files in os.walk(labels_dir):
        for fname in files:
            if fname.endswith(".txt"):
                fpath = os.path.join(root, fname)
                lines = []
                changed = False
                with open(fpath, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        # Convert class id to int
                        try:
                            class_id = str(int(float(parts[0])))
                        except Exception:
                            class_id = parts[0]  # fallback, should not happen
                        if class_id != parts[0]:
                            changed = True
                        new_line = " ".join([class_id] + parts[1:])
                        lines.append(new_line)
                # Only rewrite if something changed, to minimize disk writes
                if changed:
                    with open(fpath, 'w') as f:
                        for l in lines:
                            f.write(l + "\n")
    print("Done.")

# Example usage:
train_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\train\labels"
val_labels = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented\val\labels"
clean_yolo_labels(train_labels)
clean_yolo_labels(val_labels)
