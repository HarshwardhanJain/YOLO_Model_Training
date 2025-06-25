import os
import random
import shutil
from tqdm import tqdm

def split_dataset(
    image_source_dir, 
    label_source_dir, 
    image_dest_dir, 
    label_dest_dir, 
    move_ratio=0.2
):
    """
    Moves a portion of image-label pairs from source directories to destination directories
    based on the specified move_ratio. The remaining data stays in the source folders.
    """

    # Ensure destination directories exist
    os.makedirs(image_dest_dir, exist_ok=True)
    os.makedirs(label_dest_dir, exist_ok=True)

    # List all files in image source directory
    image_filenames = [
        fname for fname in os.listdir(image_source_dir)
        if os.path.isfile(os.path.join(image_source_dir, fname))
    ]

    # Filter image files that have a corresponding label file
    matched_filenames = [
        fname for fname in image_filenames
        if os.path.exists(os.path.join(label_source_dir, os.path.splitext(fname)[0] + '.txt'))
    ]

    # Randomize and determine how many to move
    random.shuffle(matched_filenames)
    num_to_move = int(len(matched_filenames) * move_ratio)
    filenames_to_move = matched_filenames[:num_to_move]

    print(f"🔍 Found {len(matched_filenames)} valid image-label pairs.")
    print(f"🚚 Moving {num_to_move} pairs to destination folders...")

    for filename in tqdm(filenames_to_move, desc="Transferring", unit="file"):
        base_name = os.path.splitext(filename)[0]

        image_path = os.path.join(image_source_dir, filename)
        label_path = os.path.join(label_source_dir, base_name + '.txt')

        dest_image_path = os.path.join(image_dest_dir, filename)
        dest_label_path = os.path.join(label_dest_dir, base_name + '.txt')

        shutil.move(image_path, dest_image_path)
        shutil.move(label_path, dest_label_path)

    print("Transfer complete!")

# Example usage
split_dataset(
    image_source_dir= r'Final_Dataset\images\train',   # e.g., folder1
    label_source_dir= r'Final_Dataset\labels\train',   # e.g., folder2
    image_dest_dir= r'Final_Dataset\images\val',# e.g., folder3
    label_dest_dir= r'Final_Dataset\labels\val',# e.g., folder4
    move_ratio=0.3                              # 30% moved
)
