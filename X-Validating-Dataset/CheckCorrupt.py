import os
from PIL import Image

# Path to the images directory
images_dir = r'RDD2022\images\val'

# Function to check for corrupt images
def is_image_corrupt(filepath):
    try:
        with Image.open(filepath) as img:
            img.verify()  # Verify the image without loading it into memory
        return False
    except Exception:
        return True

# List of all image files
image_files = [f for f in os.listdir(images_dir) if os.path.isfile(os.path.join(images_dir, f))]

# Identify corrupt files
corrupt_files = [f for f in image_files if is_image_corrupt(os.path.join(images_dir, f))]

# Reporting
print(f"Total images: {len(image_files)}")
print(f"Corrupt images detected: {len(corrupt_files)}")
if corrupt_files:
    print("Corrupt files:", corrupt_files)
