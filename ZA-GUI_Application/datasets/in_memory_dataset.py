# datasets/in_memory_dataset.py

import os
import random
import time
import numpy as np
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from pathlib import Path
import yaml
import traceback
import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import psutil

class InMemoryDataset(Dataset):
    def __init__(self, yaml_path, split="train", class_info=None, augment=False, verbose=True):
        self.augment = augment
        self.samples = []
        self.class_info = class_info or []

        try:
            with open(yaml_path, "r") as f:
                data_cfg = yaml.safe_load(f)
        except Exception as e:
            print("[ERROR] Failed to load YAML file:", e)
            traceback.print_exc()
            raise

        base_path = Path(data_cfg["path"])
        if split == "train":
            img_dir = base_path / data_cfg["train"]
            label_dir = base_path / "labels" / "train"
        elif split == "val":
            img_dir = base_path / data_cfg["val"]
            label_dir = base_path / "labels" / "val"
        else:
            raise ValueError(f"Unknown split: {split}")

        supported_formats = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_files = [img for img in img_dir.glob("*.*") if img.suffix.lower() in supported_formats]
        total = len(image_files)
        if verbose:
            print(f"[INFO] Loading {split} set: {total} images...")

        def load_one(img_path):
            try:
                img = Image.open(img_path).convert("RGB")
                img_np = np.array(img)
            except Exception as e:
                print(f"\n[ERROR] Failed to load image {img_path}: {e}")
                return None
            label_path = label_dir / (img_path.stem + ".txt")
            labels = []
            if label_path.exists():
                try:
                    with open(label_path, "r") as f:
                        for line in f:
                            labels.append([float(x) for x in line.strip().split()])
                except Exception as e:
                    print(f"\n[ERROR] Failed to load label {label_path}: {e}")
            return (img_np, labels)

        start_time = time.time()
        max_workers = min(32, os.cpu_count() or 4)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all jobs first
            futures = [executor.submit(load_one, img_path) for img_path in image_files]
            for future in tqdm(as_completed(futures), total=total, desc=f"{split.capitalize()} Loading", disable=not verbose):
                result = future.result()
                if result is not None:
                    self.samples.append(result)

        if verbose:
            print(f"[INFO] {split.capitalize()} loading done. {len(self.samples)} samples loaded in {time.time()-start_time:.1f}s.")
            print(f"[INFO] {split.capitalize()} set: {len(self.samples)} samples in RAM.")
            try:
                mem = psutil.virtual_memory()
                used_gb = mem.used / (1024**3)
                avail_gb = mem.available / (1024**3)
                print(f"[INFO] RAM used: {used_gb:.2f} GB, Available: {avail_gb:.2f} GB")
            except ImportError:
                print("[INFO] psutil not installed: RAM usage not available.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            img, labels = self.samples[idx]
            if self.augment:
                img = Image.fromarray(img)
                if random.random() < 0.5:
                    img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if random.random() < 0.3:
                    enhancer = ImageEnhance.Brightness(img)
                    img = enhancer.enhance(random.uniform(0.7, 1.3))
                if random.random() < 0.3:
                    angle = random.uniform(-10, 10)
                    img = img.rotate(angle, expand=True)
                img = np.array(img)
            if not isinstance(img, torch.Tensor):
                img = torch.from_numpy(img).float()
                if img.ndim == 3 and img.shape[2] in [1, 3]:
                    img = img.permute(2, 0, 1)
            if labels:
                labels = torch.tensor(labels, dtype=torch.float32)
            else:
                labels = torch.zeros((0, 5), dtype=torch.float32)
            return img, labels
        except Exception as e:
            print(f"[CRITICAL] __getitem__ failed at index {idx}: {e}")
            traceback.print_exc()
            raise
