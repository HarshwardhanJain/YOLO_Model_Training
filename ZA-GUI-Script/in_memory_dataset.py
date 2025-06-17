# in_memory_dataset.py

import random
import numpy as np
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from pathlib import Path
import yaml
import traceback
import torch

class InMemoryDataset(Dataset):
    def __init__(self, yaml_path, class_info=None, augment=False):
        print("[DEBUG] InMemoryDataset initializing...")
        self.augment = augment
        self.samples = []
        self.class_info = class_info or []

        # Load dataset YAML
        try:
            with open(yaml_path, "r") as f:
                data_cfg = yaml.safe_load(f)
        except Exception as e:
            print("[ERROR] Failed to load YAML file:", e)
            traceback.print_exc()
            raise

        base_path = Path(data_cfg["path"])
        train_dir = base_path / data_cfg["train"]
        label_dir = base_path / "labels" / "train"
        class_names = data_cfg.get("names", {})

        image_files = list(train_dir.glob("*.*"))
        supported_formats = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_files = [img for img in image_files if img.suffix.lower() in supported_formats]
        image_files = image_files[:50]  # Limit for debug

        for idx, img_path in enumerate(image_files):
            try:
                img = Image.open(img_path).convert("RGB")
                img_np = np.array(img)
                print(f"[DEBUG] Loaded {img_path.name} with shape {img_np.shape}")
            except Exception as e:
                print(f"[ERROR] Failed to load image {img_path}: {e}")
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
                    print(f"[ERROR] Failed to load label {label_path}: {e}")
                    traceback.print_exc()

            self.samples.append((img_np, labels))

        print(f"[DEBUG] Loaded {len(self.samples)} samples into RAM.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            img, labels = self.samples[idx]
            print(f"[DEBUG] __getitem__ idx={idx}, img.shape={img.shape}, labels={len(labels)}")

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

            # Always convert img to torch.Tensor, (C, H, W), float32
            if not isinstance(img, torch.Tensor):
                img = torch.from_numpy(img).float()
                if img.ndim == 3 and img.shape[2] in [1, 3]:
                    img = img.permute(2, 0, 1)  # (C, H, W)

            # Always convert labels to torch.Tensor, shape [N, 5] or [0, 5] if empty
            if labels:
                labels = torch.tensor(labels, dtype=torch.float32)
            else:
                labels = torch.zeros((0, 5), dtype=torch.float32)

            return img, labels

        except Exception as e:
            print(f"[CRITICAL] __getitem__ failed at index {idx}: {e}")
            traceback.print_exc()
            raise
