import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from tqdm import tqdm
from PIL import Image

ROOT = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\New_Split_Augmented\New_Split_Augmented\images"
EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
MAX_THREADS = 16

def find_images(root):
    paths = []
    for dirpath, _, files in os.walk(root):
        for file in files:
            if file.lower().endswith(EXT):
                paths.append(os.path.join(dirpath, file))
    return paths

def get_shape(path):
    try:
        with Image.open(path) as im:
            return path, im.size
    except Exception:
        return path, None

img_paths = find_images(ROOT)

sizes = []
shapes = []
bad = []

with ThreadPoolExecutor(MAX_THREADS) as ex:
    futs = [ex.submit(get_shape, p) for p in img_paths]
    for f in tqdm(as_completed(futs), total=len(futs)):
        path, shape = f.result()
        if shape is None:
            bad.append(path)
        else:
            w, h = shape
            sizes.append((w, h))
            shapes.append(f"{w}x{h}")

import numpy as np

if sizes:
    ws, hs = zip(*sizes)
    ws, hs = np.array(ws), np.array(hs)
    print("\n--- Image Size Summary ---")
    print(f"Total images: {len(sizes)}")
    print(f"Corrupt/Unreadable: {len(bad)}")
    print(f"Width  - min: {ws.min()}, max: {ws.max()}, mean: {ws.mean():.1f}, mode: {Counter(ws).most_common(1)[0][0]}")
    print(f"Height - min: {hs.min()}, max: {hs.max()}, mean: {hs.mean():.1f}, mode: {Counter(hs).most_common(1)[0][0]}")
    most_common_shape, count = Counter(shapes).most_common(1)[0]
    print(f"Most common shape: {most_common_shape} ({count} images)")
    print("Top 5 shapes:")
    for s, c in Counter(shapes).most_common(5):
        print(f"  {s}: {c}")
else:
    print("No images found.")

if bad:
    print("\nUnreadable/Corrupt image files:")
    for p in bad:
        print(" ", p)
