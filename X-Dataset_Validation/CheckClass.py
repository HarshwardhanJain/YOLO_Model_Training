import os

label_path = r"D:\Seminar Research - Sem 6th\YOLOv8\W - Smaller Dataset\labels\train"

invalid_files = []

for filename in os.listdir(label_path):
    if filename.endswith(".txt"):  
        with open(os.path.join(label_path, filename), "r") as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) > 0:
                    class_index = int(parts[0])
                    if class_index >= 4:  # Invalid class index
                        invalid_files.append((filename, class_index))

if invalid_files:
    print("Invalid class indices found in:")
    for file, cls in invalid_files:
        print(f"  {file}: Class {cls}")
else:
    print("All labels are correctly formatted.")
