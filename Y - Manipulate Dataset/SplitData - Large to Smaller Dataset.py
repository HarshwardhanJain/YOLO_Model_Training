import os
import shutil
import random
from tqdm import tqdm

# Define the train-validation split ratio in one place
TRAIN_RATIO = 0.7

def split_dataset(source_images, source_labels, dest_images, dest_labels, total_samples):
    """
    Splits dataset by selecting a subset of total_samples.
    """
    # Get list of image files
    image_files = [f for f in os.listdir(source_images) if os.path.isfile(os.path.join(source_images, f))]
    
    # Randomly select total_samples files
    selected_files = random.sample(image_files, min(total_samples, len(image_files)))

    # Ensure destination folders exist
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(dest_labels, exist_ok=True)

    for file in tqdm(selected_files, desc="Copying files", unit="file"):
        try:
            # Define corresponding label file
            label_file = file.rsplit('.', 1)[0] + '.txt'  # Assuming label files have .txt extension

            # Source paths
            img_src = os.path.join(source_images, file)
            lbl_src = os.path.join(source_labels, label_file)

            # Destination paths
            img_dest = os.path.join(dest_images, file)
            lbl_dest = os.path.join(dest_labels, label_file)

            # Copy files if label exists
            if os.path.exists(lbl_src):
                shutil.copy(img_src, img_dest)
                shutil.copy(lbl_src, lbl_dest)
            else:
                raise FileNotFoundError(f"Label file not found for image: {file}")
        except Exception as e:
            print(f"Error processing file {file}: {e}")
            raise

# Example usage
source_folder = "RDD2022"
destination_folder = "W - Smaller Dataset"
n_samples = 1000  # Total number of samples to use

# Apply train-validation ratio
train_samples = int(n_samples * TRAIN_RATIO)
val_samples = n_samples - train_samples

split_dataset(os.path.join(source_folder, "images/train"), os.path.join(source_folder, "labels/train"),
              os.path.join(destination_folder, "images/train"), os.path.join(destination_folder, "labels/train"),
              train_samples)

split_dataset(os.path.join(source_folder, "images/val"), os.path.join(source_folder, "labels/val"),
              os.path.join(destination_folder, "images/val"), os.path.join(destination_folder, "labels/val"),
              val_samples)
