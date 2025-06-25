import os
import shutil

YAML_MODELS = {
    "v8": [
        "yolov8.yaml", "yolov8-obb.yaml"
    ],
    "v9": [
        "yolov9c.yaml", "yolov9e.yaml", "yolov9m.yaml", "yolov9s.yaml", "yolov9t.yaml"
    ],
    "v10": [
        "yolov10b.yaml", "yolov10l.yaml", "yolov10m.yaml", "yolov10n.yaml", "yolov10s.yaml", "yolov10x.yaml"
    ],
    "11": [
        "yolo11.yaml", "yolo11-obb.yaml"
    ],
    "12": [
        "yolo12.yaml", "yolo12-obb.yaml"
    ]
}

def get_ultralytics_cfg_dir():
    import ultralytics
    ul_dir = os.path.dirname(ultralytics.__file__)
    return os.path.join(ul_dir, "cfg", "models")

def copy_selected_yaml_models(dest_dir):
    src_root = get_ultralytics_cfg_dir()
    if not os.path.isdir(dest_dir):
        os.makedirs(dest_dir, exist_ok=True)
    copied_files = []
    for version, files in YAML_MODELS.items():
        for fname in files:
            src_path = os.path.join(src_root, version, fname)
            if os.path.exists(src_path):
                dest_version_dir = os.path.join(dest_dir, version)
                os.makedirs(dest_version_dir, exist_ok=True)
                dest_path = os.path.join(dest_version_dir, fname)
                shutil.copy2(src_path, dest_path)
                copied_files.append(dest_path)
            else:
                print(f"[WARNING] Not found: {src_path}")
    print(f"Copied {len(copied_files)} YAML model files to: {dest_dir}")
    return copied_files

# Example usage:
if __name__ == "__main__":
    destination_folder = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\YOLOyaml"
    copy_selected_yaml_models(destination_folder)
