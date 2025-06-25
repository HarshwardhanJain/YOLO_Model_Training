import os
import argparse

# Map old file base names (without extension) to new meaningful names (without extension)
RENAME_FILE_MAP = {
    # X-Dataset_Validation folder
    "CheckClass": "Validate_Classes",
    "CheckCorrupt": "Detect_Corrupt_Files",
    "CheckGPU": "GPU_Validation_Notebook",
    "YolovXAvailable": "YOLO_Version_Check",

    # YA-Dataset_Manipulation folder
    "ResizeImages": "Resize_Images",
    "SplitData - Large to Smaller Dataset": "Split_Large_To_Small_Dataset",
    "SplitData-Train-Val": "Split_Train_Validation",
    "SplitData-Training-Validation": "Split_Training_Validation",
    "SplitData-TrainVal-Test": "Split_TrainVal_Test",
    "XML-2-TXT": "Convert_XML_To_TXT",

    # YB-Absolute_Path_Utils folder
    "Main_Folder_Absolute_Paths": "Main_Folder_Absolute_Paths",
    "move_yaml": "Move_YAML_Files",
    "YAML_Folder_Absolute_Paths": "YAML_Folder_Absolute_Paths",

    # Z-Core_Processing folder
    "CheckDataset": "Dataset_Check",
    "main": "Main_Application",

    # ZA-GUI_Application folder
    "GUI_Code": "GUI_Main",
    "in_memory_dataset": "InMemory_Dataset",

    # ZC-Image_Prediction_Module folder
    "find_inference_speed": "Inference_Speed_Test",
    "Model_Predictions_Image": "Image_Model_Predictions",
    "Model_Predictions_Recorded_Video": "Video_Model_Predictions",

    # Add more mappings as needed
}

def rename_py_files(root_dir):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            # Only process .py and .ipynb files
            name, ext = os.path.splitext(fname)
            if ext.lower() not in ['.py', '.ipynb']:
                continue

            if name in RENAME_FILE_MAP:
                new_name = RENAME_FILE_MAP[name] + ext
                old_path = os.path.join(dirpath, fname)
                new_path = os.path.join(dirpath, new_name)
                if os.path.exists(new_path):
                    print(f"Skipping rename (target exists): {old_path} -> {new_path}")
                    continue
                os.rename(old_path, new_path)
                print(f"Renamed file: {old_path} -> {new_path}")

def main():
    parser = argparse.ArgumentParser(description="Rename .py and .ipynb files to meaningful names.")
    parser.add_argument('--root', type=str, required=True, help="Root directory to start renaming from")
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        print(f"Error: The path '{args.root}' is not a valid directory.")
        return

    rename_py_files(args.root)
    print("File renaming completed.")

if __name__ == "__main__":
    main()
