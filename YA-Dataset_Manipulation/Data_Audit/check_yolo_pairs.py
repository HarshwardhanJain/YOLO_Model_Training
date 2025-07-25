import os
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

image_exts = {".jpg", ".jpeg", ".png"}
label_ext = ".txt"

def get_stems_in_dir(directory, exts):
    all_files = os.listdir(directory)
    stems = set()
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(tqdm(executor.map(
            lambda f: os.path.splitext(f)[0] if os.path.splitext(f)[1].lower() in exts else None,
            all_files
        ), total=len(all_files), desc=f"Scanning {os.path.basename(directory)}"))
    for res in results:
        if res:
            stems.add(res)
    return stems

def check_split(images_dir, labels_dir, split):
    images_split_dir = os.path.join(images_dir, split)
    labels_split_dir = os.path.join(labels_dir, split)
    images = get_stems_in_dir(images_split_dir, image_exts)
    labels = get_stems_in_dir(labels_split_dir, {label_ext})

    images_without_label = images - labels
    labels_without_image = labels - images

    return {
        "split": split,
        "missing_labels": images_without_label,
        "missing_images": labels_without_image
    }

if __name__ == "__main__":
    images_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\images"
    labels_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\labels"
    
    all_results = []
    for split in ["train", "val"]:
        result = check_split(images_dir, labels_dir, split)
        all_results.append(result)

    print("\n=== Aggregate Summary ===")
    total_missing_labels = 0
    total_missing_images = 0
    for res in all_results:
        ml = len(res["missing_labels"])
        mi = len(res["missing_images"])
        total_missing_labels += ml
        total_missing_images += mi
        print(f"[{res['split'].upper()}] Images with NO label: {ml}")
        print(f"[{res['split'].upper()}] Labels with NO image: {mi}")
    print(f"\nTOTAL images with NO label: {total_missing_labels}")
    print(f"TOTAL labels with NO image: {total_missing_images}")
