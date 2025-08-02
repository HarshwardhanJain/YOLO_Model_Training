import os
from PIL import Image, ImageFilter
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# ←– CONFIGURATION
src_dir           = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Extended_New_Dataset"
dst_dir           = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\Extended_New_Dataset_Processed"
min_side          = 320
max_long_side     = 1024
pad_to_square     = True
apply_sharpen     = True
sharpen_radius    = 2.0
sharpen_percent   = 150.0
sharpen_threshold = 3
num_threads       = 12  # adjust per CPU

def process_one(img_src, lbl_src, img_dst, lbl_dst, fname):
    if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
        return

    img_path = os.path.join(img_src, fname)
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception:
        return

    old_w, old_h = img.size

    if min(old_w, old_h) < min_side:
        return

    # Downscale large images
    if max(old_w, old_h) > max_long_side:
        scale = max_long_side / max(old_w, old_h)
        new_w = int(old_w * scale)
        new_h = int(old_h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
    else:
        new_w, new_h = old_w, old_h

    # Pad to square if needed
    pad_x = pad_y = 0
    final_w, final_h = new_w, new_h
    if pad_to_square and new_w != new_h:
        size = max(new_w, new_h)
        background = Image.new('RGB', (size, size), (114, 114, 114))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        background.paste(img, (pad_x, pad_y))
        img = background
        final_w = final_h = size

    # Sharpen
    if apply_sharpen:
        img = img.filter(ImageFilter.UnsharpMask(
            radius=sharpen_radius,
            percent=int(sharpen_percent),
            threshold=int(sharpen_threshold)
        ))

    # Save processed image
    os.makedirs(img_dst, exist_ok=True)
    dst_img_path = os.path.join(img_dst, fname)
    img.save(dst_img_path)

    # Adjust and save label
    label_name     = os.path.splitext(fname)[0] + '.txt'
    src_label_path = os.path.join(lbl_src, label_name)
    dst_label_path = os.path.join(lbl_dst, label_name)
    if not os.path.exists(src_label_path):
        return

    with open(src_label_path, 'r') as f:
        lines = f.read().strip().splitlines()

    out_lines = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, x_rel, y_rel, w_rel, h_rel = parts
        x_rel, y_rel, w_rel, h_rel = map(float, (x_rel, y_rel, w_rel, h_rel))
        x_abs = x_rel * new_w
        y_abs = y_rel * new_h
        w_abs = w_rel * new_w
        h_abs = h_rel * new_h
        x_abs += pad_x
        y_abs += pad_y
        x_new = x_abs / final_w
        y_new = y_abs / final_h
        w_new = w_abs / final_w
        h_new = h_abs / final_h
        out_lines.append(f"{cls} {x_new:.6f} {y_new:.6f} {w_new:.6f} {h_new:.6f}")

    os.makedirs(lbl_dst, exist_ok=True)
    with open(dst_label_path, 'w') as f:
        f.write('\n'.join(out_lines))

def process_split(split):
    img_src = os.path.join(src_dir, 'images', split)
    lbl_src = os.path.join(src_dir, 'labels', split)
    img_dst = os.path.join(dst_dir, 'images', split)
    lbl_dst = os.path.join(dst_dir, 'labels', split)
    os.makedirs(img_dst, exist_ok=True)
    os.makedirs(lbl_dst, exist_ok=True)
    img_files = [f for f in os.listdir(img_src) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        list(tqdm(
            executor.map(lambda fname: process_one(img_src, lbl_src, img_dst, lbl_dst, fname), img_files),
            total=len(img_files), desc=f"Processing {split}"
        ))

if __name__ == '__main__':
    for split in ['train', 'val']:
        process_split(split)
    print(f"\nPreprocessed dataset created at: {dst_dir}")
