import os
import shutil
import random

# Paths to the original dataset
images_dir = r'RDD2022\images\main'
labels_dir = r'RDD2022\labels\main'

# Paths to the new directories
train_images_dir = r'RDD2022\images\train'
train_labels_dir = r'RDD2022\labels\train'
val_images_dir = r'RDD2022\images\val'
val_labels_dir = r'RDD2022\labels\val'

# Create directories if they don't exist
for directory in [train_images_dir, train_labels_dir, val_images_dir, val_labels_dir]:
    os.makedirs(directory, exist_ok=True)

# List of all image files
image_files = [f for f in os.listdir(images_dir) if os.path.isfile(os.path.join(images_dir, f))]

# Shuffle the data randomly
random.shuffle(image_files)

# Split the data
split_index = int(0.8 * len(image_files))
train_files = image_files[:split_index]
val_files = image_files[split_index:]

# Function to copy images and labels
def copy_files(files, dest_images_dir, dest_labels_dir):
    for file in files:
        # Copy image
        shutil.copy(os.path.join(images_dir, file), os.path.join(dest_images_dir, file))

        # Copy corresponding label
        label_file = os.path.splitext(file)[0] + '.txt'  # Assuming label files are .txt
        if os.path.exists(os.path.join(labels_dir, label_file)):
            shutil.copy(os.path.join(labels_dir, label_file), os.path.join(dest_labels_dir, label_file))

# Copy files to train and val directories
copy_files(train_files, train_images_dir, train_labels_dir)
copy_files(val_files, val_images_dir, val_labels_dir)

print(f"Total images: {len(image_files)}")
print(f"Training images: {len(train_files)}")
print(f"Validation images: {len(val_files)}")
