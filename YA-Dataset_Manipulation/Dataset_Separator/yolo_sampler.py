import os
import random
import shutil
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def sample_yolo_pairs_split(
    src_dir,
    output_dir,
    n,
    train_ratio=0.7,
    image_exts=('.jpg', '.jpeg', '.png')
):
    def get_valid_pairs(images_dir, labels_dir):
        pairs = []
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            return pairs
        for file in os.listdir(images_dir):
            if file.lower().endswith(image_exts):
                name, _ = os.path.splitext(file)
                label_file = name + '.txt'
                label_path = os.path.join(labels_dir, label_file)
                if os.path.isfile(label_path):
                    pairs.append((os.path.join(images_dir, file), label_path))
        return pairs

    # Collect train and val pairs (with your structure)
    train_pairs = get_valid_pairs(
        os.path.join(src_dir, 'images', 'train'),
        os.path.join(src_dir, 'labels', 'train')
    )
    val_pairs = get_valid_pairs(
        os.path.join(src_dir, 'images', 'val'),
        os.path.join(src_dir, 'labels', 'val')
    )

    n_train = int(n * train_ratio)
    n_val = n - n_train

    print(f"Train pairs available: {len(train_pairs)}, Sampling: {n_train}")
    print(f"Val pairs available: {len(val_pairs)}, Sampling: {n_val}")

    if len(train_pairs) < n_train:
        print(f"Warning: Only {len(train_pairs)} train pairs available, using all.")
        n_train = len(train_pairs)
    if len(val_pairs) < n_val:
        print(f"Warning: Only {len(val_pairs)} val pairs available, using all.")
        n_val = len(val_pairs)

    train_sampled = random.sample(train_pairs, n_train)
    val_sampled = random.sample(val_pairs, n_val)

    all_samples = [('train', pair) for pair in train_sampled] + [('val', pair) for pair in val_sampled]

    # Prepare output directories
    for split in ['train', 'val']:
        out_images_dir = os.path.join(output_dir, 'images', split)
        out_labels_dir = os.path.join(output_dir, 'labels', split)
        os.makedirs(out_images_dir, exist_ok=True)
        os.makedirs(out_labels_dir, exist_ok=True)

    def copy_pair(split_and_pair):
        split, (img_path, lbl_path) = split_and_pair
        out_images_dir = os.path.join(output_dir, 'images', split)
        out_labels_dir = os.path.join(output_dir, 'labels', split)
        img_name = os.path.basename(img_path)
        lbl_name = os.path.basename(lbl_path)
        shutil.copy2(img_path, os.path.join(out_images_dir, img_name))
        shutil.copy2(lbl_path, os.path.join(out_labels_dir, lbl_name))

    # Multithreading with progress bar
    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(copy_pair, sp) for sp in all_samples]
        for _ in tqdm(as_completed(futures), total=len(futures), desc='Copying pairs'):
            pass

    print(f"Copied {len(train_sampled)} train pairs and {len(val_sampled)} val pairs to {output_dir}")

if __name__ == '__main__':
    src_dir = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented"
    output_dir = r"W2-Smaller-Dataset"
    n = 1000
    train_ratio = 0.7

    sample_yolo_pairs_split(src_dir, output_dir, n, train_ratio)
