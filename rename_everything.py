import os
import argparse
import re

# Mapping only for the descriptive part (without prefix)
DESC_RENAME_MAP = {
    "Validating-Dataset": "Dataset_Validation",
    "Manipulate-Dataset": "Dataset_Manipulation",
    "Find-Absolute-Paths": "Absolute_Path_Utils",
    "Main": "Core_Processing",
    "Main-Output-Folder": "Model_Outputs",
    "GUI-Script": "GUI_Application",
    "YOLO-Trainer-Installer": "Installer_Package",
    "Image-Predictions": "Image_Prediction_Module",
}

def rename_with_prefix(name, mapping):
    """
    Extract prefix (letters + optional digits + dash), then rename descriptive part if in mapping.
    Example: 'X-Validating-Dataset' -> prefix='X-', desc='Validating-Dataset'
    """
    match = re.match(r"^([A-Z]+\d*-)(.+)$", name)
    if not match:
        return None
    prefix, desc = match.groups()
    if desc in mapping:
        return prefix + mapping[desc]
    return None

def rename_items(root_dir):
    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=False):
        # Rename directories first (bottom up)
        for dirname in dirnames:
            new_name = rename_with_prefix(dirname, DESC_RENAME_MAP)
            if new_name:
                old_path = os.path.join(dirpath, dirname)
                new_path = os.path.join(dirpath, new_name)
                if not os.path.exists(new_path):
                    os.rename(old_path, new_path)
                    print(f"Renamed folder: {old_path} --> {new_path}")
                else:
                    print(f"Skipping folder rename (target exists): {old_path} --> {new_path}")

        # Optionally, rename files similarly if you want

def main():
    parser = argparse.ArgumentParser(description="Rename folders preserving order prefix.")
    parser.add_argument('--root', type=str, required=True, help="Root folder path")
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        print(f"Error: {args.root} is not a valid directory.")
        return

    rename_items(args.root)
    print("Done renaming.")

if __name__ == "__main__":
    main()
