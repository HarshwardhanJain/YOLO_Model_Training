import os
import random
import shutil
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def sample_yolo_mixed_pairs(
    src_dir,
    output_dir,
    n,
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

    train_pairs = get_valid_pairs(
        os.path.join(src_dir, 'images', 'train'),
        os.path.join(src_dir, 'labels', 'train')
    )
    val_pairs = get_valid_pairs(
        os.path.join(src_dir, 'images', 'val'),
        os.path.join(src_dir, 'labels', 'val')
    )
    all_pairs = train_pairs + val_pairs

    print(f"Total available pairs: {len(all_pairs)}, Sampling: {n}")

    if len(all_pairs) < n:
        print(f"Warning: Only {len(all_pairs)} pairs available, using all.")
        n = len(all_pairs)

    sampled = random.sample(all_pairs, n)

    out_images_dir = os.path.join(output_dir, 'images')
    out_labels_dir = os.path.join(output_dir, 'labels')
    os.makedirs(out_images_dir, exist_ok=True)
    os.makedirs(out_labels_dir, exist_ok=True)

    def copy_pair(pair):
        img_path, lbl_path = pair
        img_name = os.path.basename(img_path)
        lbl_name = os.path.basename(lbl_path)
        shutil.copy2(img_path, os.path.join(out_images_dir, img_name))
        shutil.copy2(lbl_path, os.path.join(out_labels_dir, lbl_name))

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(copy_pair, pair) for pair in sampled]
        for _ in tqdm(as_completed(futures), total=len(futures), desc='Copying mixed pairs'):
            pass

    print(f"Copied {len(sampled)} pairs to {output_dir}")

if __name__ == '__main__':
    src_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\New_Split_Augmented\New_Split_Augmented"
    output_dir = r"test_folder"
    n = 100

    sample_yolo_mixed_pairs(src_dir, output_dir, n)
