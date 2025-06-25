import os
import shutil
from tqdm import tqdm

# ================================
# Folder Path Variables
# ================================
# Folder containing label files (TXT files)
LABEL_FOLDER = r'Labels-Only\Z-Combined_Labels'

# Folder containing image files
IMAGE_FOLDER = r'Images-Only\Train_Val_Images'

# Output folder for images that have a corresponding label file
OUTPUT_IMAGE_WITH_LABELS_FOLDER = r'Final_Dataset\images\train'

# Output folder for label files corresponding to images that have labels
OUTPUT_LABELS_FOLDER = r'Final_Dataset\labels\train'

# Output folder for images that do NOT have a corresponding label file
OUTPUT_IMAGE_WITHOUT_LABELS_FOLDER = r'Images-Only\test'


# ================================
# Create output directories if they don't exist
# ================================
output_dirs = [
    OUTPUT_IMAGE_WITH_LABELS_FOLDER,
    OUTPUT_LABELS_FOLDER,
    OUTPUT_IMAGE_WITHOUT_LABELS_FOLDER
]

for folder in output_dirs:
    os.makedirs(folder, exist_ok=True)

# ================================
# Process Images and Separate Them
# ================================
# List all image files from IMAGE_FOLDER (adjust the extension filters as needed)
# For example, here we assume images are either .jpg or .png files.
image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
image_files = [f for f in os.listdir(IMAGE_FOLDER)
               if os.path.splitext(f)[1].lower() in image_extensions]

# Process each image with a progress bar
for image_file in tqdm(image_files, desc="Processing images"):
    image_path = os.path.join(IMAGE_FOLDER, image_file)
    # Get the base filename without extension
    base_name = os.path.splitext(image_file)[0]
    # Assume that the matching label file has a .txt extension
    label_file_name = base_name + '.txt'
    label_file_path = os.path.join(LABEL_FOLDER, label_file_name)

    # Check if the label file exists
    if os.path.exists(label_file_path):
        # Copy image to folder for images with labels
        shutil.copy(image_path, os.path.join(OUTPUT_IMAGE_WITH_LABELS_FOLDER, image_file))
        # Copy label file to corresponding label folder
        shutil.copy(label_file_path, os.path.join(OUTPUT_LABELS_FOLDER, label_file_name))
    else:
        # If no matching label file exists, copy image to the folder for images without labels
        shutil.copy(image_path, os.path.join(OUTPUT_IMAGE_WITHOUT_LABELS_FOLDER, image_file))

print("Separation complete!")
