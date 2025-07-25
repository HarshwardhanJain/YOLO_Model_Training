import os

def remove_images_with_no_label(images_root, labels_root, exts=(".jpg", ".jpeg", ".png")):
    for split in ["train", "val"]:
        images_dir = os.path.join(images_root, split)
        labels_dir = os.path.join(labels_root, split)
        images = set(os.path.splitext(f)[0] for f in os.listdir(images_dir) if os.path.splitext(f)[1].lower() in exts)
        labels = set(os.path.splitext(f)[0] for f in os.listdir(labels_dir) if f.endswith(".txt"))
        images_without_label = images - labels
        print(f"[{split}] Images to delete (no label): {len(images_without_label)}")
        for stem in images_without_label:
            for ext in exts:
                img_path = os.path.join(images_dir, stem + ext)
                if os.path.exists(img_path):
                    os.remove(img_path)

images_root = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\images"
labels_root = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Main_Split_Augmented\Main_Split_Augmented\labels"
remove_images_with_no_label(images_root, labels_root)
