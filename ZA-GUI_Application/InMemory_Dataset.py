# in_memory_dataset.py

import random
import sys
import time
import numpy as np
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from pathlib import Path
import yaml
import traceback
import torch

class InMemoryDataset(Dataset):
    def __init__(self, yaml_path, split="train", class_info=None, augment=False, verbose=True):
        """
        Args:
            yaml_path: Path to YOLO data yaml
            split: 'train' or 'val'
            class_info: Optional list of class dicts
            augment: Enable light augmentations
            verbose: Print progress to stdout
        """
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

        start_time = time.time()
        for idx, img_path in enumerate(image_files):
            try:
                img = Image.open(img_path).convert("RGB")
                img_np = np.array(img)
            except Exception as e:
                print(f"\n[ERROR] Failed to load image {img_path}: {e}")
                traceback.print_exc()
                continue

            label_path = label_dir / (img_path.stem + ".txt")
            labels = []
            if label_path.exists():
                try:
                    with open(label_path, "r") as f:
                        for line in f:
                            labels.append([float(x) for x in line.strip().split()])
                except Exception as e:
                    print(f"\n[ERROR] Failed to load label {label_path}: {e}")
                    traceback.print_exc()

            self.samples.append((img_np, labels))

            # Real-time progress update
            elapsed = time.time() - start_time
            percent = 100.0 * (idx + 1) / total if total else 100.0
            if verbose:
                sys.stdout.write(
                    f"\r[INFO] {split.capitalize()} Progress: {idx+1}/{total} ({percent:.1f}%) | Elapsed: {elapsed:.1f}s"
                )
                sys.stdout.flush()
        if verbose:
            print()
            print(f"[INFO] {split.capitalize()} loading done. {total} samples loaded in {time.time()-start_time:.1f}s.")

        if verbose:
            print(f"[INFO] {split.capitalize()} set: {len(self.samples)} samples in RAM.")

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
