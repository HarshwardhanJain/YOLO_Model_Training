import os
import sys
import json
import yaml
import logging
import logging.handlers
import subprocess
import torch
import traceback
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
from PyQt6.QtWidgets import QCheckBox

# Optional: for CPU/RAM stats
try:
    import psutil
except ImportError:
    psutil = None

from PyQt6.QtCore import Qt, QSettings
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QStackedWidget,
    QListWidget, QHBoxLayout, QMessageBox
)
from PyQt6.QtGui import QIcon

os.environ["YOLO_IGNORE_PERSISTENT_CACHE_ERRORS"] = "1"
from ultralytics import YOLO

# ---------------- Helper for resource paths ----------------
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS  # PyInstaller puts resources here
    except AttributeError:
        base_path = os.path.dirname(__file__)
    return os.path.join(base_path, relative_path)

# ---- In‑Memory Dataset Stub ----
class InMemoryDataset(Dataset):
    def __init__(self, yaml_path, augment=False):
        from pathlib import Path
        from PIL import Image, ImageEnhance
        import numpy as np
        import yaml
        import random

        self.augment = augment  # <- Augmentation toggle!

        # Load dataset structure
        with open(yaml_path, "r") as f:
            data_cfg = yaml.safe_load(f)

        self.samples = []
        base_path = Path(data_cfg["path"])
        train_dir = base_path / data_cfg["train"]
        label_dir = base_path / "labels" / "train"  # YOLO labels
        class_names = data_cfg.get("names", {})

        image_files = list(train_dir.glob("*.*"))
        supported_formats = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for img_path in image_files:
            if img_path.suffix.lower() not in supported_formats:
                continue

            try:
                img = Image.open(img_path).convert("RGB")
                img_np = np.array(img)
            except Exception as e:
                print(f"Failed to load image {img_path}: {e}")
                continue

            label_path = label_dir / (img_path.stem + ".txt")
            labels = []
            if label_path.exists():
                try:
                    with open(label_path, "r") as f:
                        for line in f:
                            labels.append([float(x) for x in line.strip().split()])
                except Exception as e:
                    print(f"Failed to load label {label_path}: {e}")

            self.samples.append((img_np, labels))

        print(f"Loaded {len(self.samples)} samples into RAM.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import numpy as np
        from PIL import Image, ImageEnhance
        import random

        img, labels = self.samples[idx]

        if self.augment:
            img = Image.fromarray(img)

            # Random Horizontal Flip
            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            # Random Brightness
            if random.random() < 0.3:
                enhancer = ImageEnhance.Brightness(img)
                img = enhancer.enhance(random.uniform(0.7, 1.3))

            # Random Rotation
            if random.random() < 0.3:
                angle = random.uniform(-10, 10)
                img = img.rotate(angle, expand=True)

            img = np.array(img)  # back to numpy array

        return img, labels

# ---------------- GUI Logging Setup ----------------
base_path = os.path.dirname(sys.executable if getattr(sys, 'frozen', False) else __file__)
app_log_dir = os.path.join(base_path, "logs")
os.makedirs(app_log_dir, exist_ok=True)
app_log_file = os.path.join(app_log_dir, "app_gui.log")

gui_handler = logging.handlers.RotatingFileHandler(
    app_log_file, maxBytes=5*1024*1024, backupCount=3, encoding='utf-8'
)
gui_formatter = logging.Formatter(
    "%(asctime)s.%(msecs)03d [GUI] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
gui_handler.setFormatter(gui_formatter)
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)
root_logger.addHandler(gui_handler)
root_logger.addHandler(logging.StreamHandler(sys.stdout))
logging.getLogger("matplotlib").setLevel(logging.WARNING)

# ---------------- Utility for safe slot wrapping ----------------
def safe_slot(fn):
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            logging.error("Exception in %s:\n%s", fn.__name__, traceback.format_exc())
            QMessageBox.critical(None, "Error",
                                 f"An unexpected error occurred in {fn.__name__}.\n"
                                 "Check logs for details.")
    return wrapper

# ---------------- Training Worker ----------------
def training_worker():
    import os, sys, json, logging, torch, traceback
    from datetime import datetime
    from torch.utils.data import DataLoader

    # Step 1: Parse arguments safely
    print(f"[Worker] Arguments received: {sys.argv}")

    if "--train" not in sys.argv:
        print("Missing '--train' argument! Usage: GUI_Code.exe --train CONFIG_PATH.json")
        sys.exit(1)

    try:
        config_index = sys.argv.index("--train") + 1
        config_path = sys.argv[config_index]
    except (ValueError, IndexError):
        print("Error: No config path provided after '--train'.")
        sys.exit(1)

    if not os.path.isfile(config_path):
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    print(f"[Worker] Loading training config: {config_path}")

    # Step 2: Load configuration JSON
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except Exception as e:
        print(f"Failed to load JSON config: {e}")
        sys.exit(1)

    run_id = config.get("run_id", datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output_dir = os.path.dirname(config_path)

    # Step 3: Setup logging to worker.log inside output directory
    os.makedirs(output_dir, exist_ok=True)
    worker_log_path = os.path.join(output_dir, f"worker_{run_id}.log")

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s.%(msecs)03d [Worker] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(worker_log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout)  # Also show in console
        ]
    )

    logging.info("Worker started with config: %s", config_path)

    # Step 4: Setup device (GPU / CPU)
    device_str = config.get("device", "cpu")
    if device_str.startswith("cuda") and torch.cuda.is_available():
        try:
            gpu_idx = int(device_str.split(":", 1)[1])
            torch.cuda.set_device(gpu_idx)
            free, total = torch.cuda.mem_get_info(gpu_idx)
            logging.info("Using GPU %d (free %dMB)", gpu_idx, free // 1024**2)
        except Exception as e:
            logging.warning("Failed to set CUDA device '%s', fallback to CPU. Error: %s", device_str, e)
            device_str = "cpu"
    else:
        logging.info("Using CPU")

    # Step 5: Initialize YOLO model
    try:
        from ultralytics import YOLO
        model = YOLO(config["model_path"])
    except Exception as e:
        logging.error("Failed to load YOLO model: %s", e)
        sys.exit(1)

    project = os.path.join(os.path.dirname(config["yaml_path"]), "runs")
    name = run_id

    # Step 6: Gather valid YOLO parameters
    valid_yolo_keys = {
        "epochs", "imgsz", "batch", "device", "name", "workers",
        "lr0", "lrf", "momentum", "weight_decay",
        "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
        "box", "cls", "dfl", "label_smoothing",
        "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
        "mosaic", "mixup", "copy_paste",
        "conf", "iou", "max_det"
    }
    yolo_params = {k: config[k] for k in valid_yolo_keys if k in config}
    yolo_params["device"] = device_str

    logging.debug("YOLO training parameters: %s", yolo_params)

    # Step 7: Launch training
    try:
        if config.get("in_memory", False):
            logging.info("Using in-memory dataset for training.")

            # Create custom Dataset and DataLoader
            dataset = InMemoryDataset(config["yaml_path"], augment=config.get("augment", False))
            loader = DataLoader(
                dataset,
                batch_size=config.get("batch", 1),
                num_workers=config.get("workers", 1),
                pin_memory=config.get("pin_memory", False),
                persistent_workers=config.get("persistent_workers", False),
                prefetch_factor=config.get("prefetch_factor", 2)
            )

            # Start training
            model.train(
                dataloader=loader,
                project=project,
                name=name,
                exist_ok=True,
                optimizer="sgd",
                **{k: v for k, v in yolo_params.items() if k not in {"workers", "batch"}}
            )
        else:
            logging.info("Using on-disk dataloader (from yaml).")

            def _do_train(batch_size):
                yolo_params["batch"] = batch_size
                return model.train(
                    data=config["yaml_path"],
                    project=project,
                    name=name,
                    exist_ok=True,
                    optimizer="sgd",
                    **yolo_params
                )

            try:
                _do_train(config.get("batch", 1))
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logging.warning("OOM error detected. Reducing batch size and retrying...")
                    torch.cuda.empty_cache()
                    new_bs = max(1, config["batch"] // 2)
                    _do_train(new_bs)
                else:
                    raise

    except Exception:
        logging.error("Training failed:\n%s", traceback.format_exc())
        sys.exit(1)

    # Step 8: Final resource report
    logging.info("Training completed successfully.")

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        logging.info("GPU memory after training: free %dMB / total %dMB", free // 1024**2, total // 1024**2)

    if psutil:
        mem = psutil.virtual_memory()
        logging.info("RAM used after training: %dMB", mem.used // (1024 * 1024))

    sys.exit(0)

# ---------------- Main GUI Application ----------------
class YOLOTrainer(QWidget):
    def __init__(self):
        super().__init__()
        # ——— Basic window setup ———
        self.setWindowTitle("YOLO Training UI")
        self.setGeometry(100, 100, 600, 800)
        icon_path = resource_path("icon.ico")
        if not os.path.isfile(icon_path):
            logging.error("Icon file not found: %s", icon_path)
        self.setWindowIcon(QIcon(icon_path))

        # ——— Persist & restore window geometry & state ———
        self.settings = QSettings("YourOrgName", "YOLOTrainerUI")
        geom = self.settings.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)
        state = self.settings.value(
            "windowState",
            Qt.WindowState.WindowNoState.value,
            type=int
        )
        if state == Qt.WindowState.WindowMaximized.value:
            self.setWindowState(Qt.WindowState.WindowMaximized)

        # ——— UI state variables ———
        self.model_paths = []
        self.dataset_path = None
        self.train_path = None
        self.val_path = None
        self.class_names = {}
        self.output_dir = None

        # ——— Build stacked pages ———
        self.stack = QStackedWidget()
        layout = QVBoxLayout(self)
        layout.addWidget(self.stack)
        self._build_pages()
        self._setup_param_change_logging()
        self._load_last_output_dir()
        self._load_settings()
        self.stack.setCurrentIndex(1)

    # Build all six pages
    def _build_pages(self):
        self._init_page_zero()
        self._init_page_one()
        self._init_page_two()
        self._init_page_three()
        self._init_page_four()
        self._init_page_five()
        self._init_page_six()

    # Safe wrapper to log page transitions
    @safe_slot
    def go_to_page(self, idx):
        prev = self.stack.currentIndex()
        logging.debug("Navigate: %d -> %d", prev, idx)
        self.stack.setCurrentIndex(idx)

    def _init_page_zero(self):
        p = QWidget()
        l = QVBoxLayout()

        l.addWidget(QLabel("Advanced Data Loading Options",
                        alignment=Qt.AlignmentFlag.AlignCenter))

        self.cache_checkbox = QCheckBox("Enable Dataset Cache")
        l.addWidget(self.cache_checkbox)

        self.pinmemory_checkbox = QCheckBox("Use Pin Memory")
        l.addWidget(self.pinmemory_checkbox)

        self.persistent_checkbox = QCheckBox("Persistent Workers")
        l.addWidget(self.persistent_checkbox)

        pf_h = QHBoxLayout()
        pf_h.addWidget(QLabel("Prefetch Factor:"))
        self.prefetch_spinbox = QSpinBox()
        self.prefetch_spinbox.setRange(1, 10)
        self.prefetch_spinbox.setValue(2)
        pf_h.addWidget(self.prefetch_spinbox)
        l.addLayout(pf_h)

        self.inmemory_checkbox = QCheckBox("Use In‑Memory Dataset")
        l.addWidget(self.inmemory_checkbox)

        self.augment_checkbox = QCheckBox("Enable Light Augmentation (RAM Only)")
        self.augment_checkbox.setChecked(False)  # Default OFF
        l.addWidget(self.augment_checkbox)

        nav = QHBoxLayout()
        prev = QPushButton("Prev")
        prev.clicked.connect(lambda: self.go_to_page(6))
        nxt = QPushButton("Next")
        nxt.clicked.connect(lambda: self.go_to_page(1))
        nav.addWidget(prev)
        nav.addStretch()
        nav.addWidget(nxt)
        l.addLayout(nav)

        p.setLayout(l)
        self.stack.insertWidget(0, p)

    # Page 1: Data & Experiment Setup
    def _init_page_one(self):
        p = QWidget(); l = QVBoxLayout()
        header = QLabel("Data & Experiment Setup", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(header)
        
        # Model selection
        self.model_label = QLabel("Select Model: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(self.model_label)
        b = QPushButton("Browse Models"); b.clicked.connect(self._log_action(self.select_models, "Browse Models")); l.addWidget(b)
        
        # Dataset/train/val
        for attr, text, handler in [
            ("dataset_path", "Select Dataset", self.select_dataset),
            ("train_path",   "Select Train",   self.select_train),
            ("val_path",     "Select Validation", self.select_val)
        ]:
            lbl = QLabel(f"{text}: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
            setattr(self, f"{attr}_label", lbl)
            l.addWidget(lbl)
            btn = QPushButton(text); btn.clicked.connect(self._log_action(handler, text)); l.addWidget(btn)
        
        # Classes
        l.addWidget(QLabel("Classes:"))
        self.class_list = QListWidget(); l.addWidget(self.class_list)
        self.class_input = QLineEdit(); l.addWidget(self.class_input)
        h = QHBoxLayout()
        b = QPushButton("Add Class"); b.clicked.connect(self._log_action(self.add_class, "Add Class")); h.addWidget(b)
        b = QPushButton("Remove Class"); b.clicked.connect(self._log_action(self.remove_class, "Remove Class")); h.addWidget(b)
        l.addLayout(h)
        
        # Basic settings
        self.epochs_input = self.create_spinbox("Epochs:", 1, 999, 300, l)
        self.imgsz_input = self.create_combobox("Image Size:", ["320","416","512","640","1280"], 3, l)
        self.batch_input = self.create_spinbox("Batch Size:", 1, 999, 16, l)
        self.device_input = self.create_combobox("Device:", ["cuda","cpu"], 0, l)
        self.workers_input = self.create_spinbox("Workers:", 1, 999, 8, l)
        hname = QHBoxLayout(); hname.addWidget(QLabel("Experiment Name:"))
        self.name_input = QLineEdit("exp"); hname.addWidget(self.name_input); l.addLayout(hname)
        
        # Navigation buttons
        nav = QHBoxLayout()
        bprev = QPushButton("Prev"); bprev.clicked.connect(lambda: self.go_to_page(0)); nav.addWidget(bprev)
        nav.addStretch()
        bnav  = QPushButton("Next"); bnav .clicked.connect(lambda: self.go_to_page(2)); nav.addWidget(bnav)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 2: Optimizer & LR Schedule
    def _init_page_two(self):
        p = QWidget(); l = QVBoxLayout()
        header = QLabel("Optimizer & LR Schedule", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(header)
        self.lr0_input = self.create_doublespinbox("Initial LR:", 1e-6, 1.0, 0.01, l)
        self.lrf_input = self.create_doublespinbox("Final LR Factor:", 0.0, 1.0, 0.01, l)
        self.momentum_input = self.create_doublespinbox("Momentum:", 0.0, 1.0, 0.937, l)
        self.weight_decay_input = self.create_doublespinbox("Weight Decay:", 0.0, 1.0, 0.0005, l)
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(1)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(3)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 3: Warmup & Loss Gains
    def _init_page_three(self):
        p = QWidget(); l = QVBoxLayout()
        header = QLabel("Warmup & Loss Gains", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(header)
        self.warmup_epochs_input = self.create_doublespinbox("Warmup Epochs:", 0.0, 10.0, 3.0, l)
        self.warmup_momentum_input = self.create_doublespinbox("Warmup Momentum:", 0.0, 1.0, 0.8, l)
        self.warmup_bias_lr_input = self.create_doublespinbox("Warmup Bias LR:", 0.0, 1.0, 0.1, l)
        self.box_input = self.create_doublespinbox("Box Loss Gain:", 0.0, 1.0, 0.05, l)
        self.cls_input = self.create_doublespinbox("Class Loss Gain:", 0.0, 1.0, 0.5, l)
        self.dfl_input = self.create_doublespinbox("DFL Gain:", 0.0, 5.0, 1.5, l)
        self.label_smoothing_input = self.create_doublespinbox("Label Smoothing:", 0.0, 1.0, 0.0, l)
        self.anchor_t_input = self.create_doublespinbox("Anchor Threshold:", 0.0, 10.0, 4.0, l)
        self.fl_gamma_input = self.create_doublespinbox("Focal Loss Gamma:", 0.0, 5.0, 0.0, l)
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(2)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(4)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 4: Data Augmentation
    def _init_page_four(self):
        p = QWidget(); l = QVBoxLayout()
        header = QLabel("Data Augmentation", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(header)
        self.hsv_h_input = self.create_doublespinbox("Hue Augment:", 0.0, 1.0, 0.015, l)
        self.hsv_s_input = self.create_doublespinbox("Sat Augment:", 0.0, 1.0, 0.7, l)
        self.hsv_v_input = self.create_doublespinbox("Val Augment:", 0.0, 1.0, 0.4, l)
        self.degrees_input = self.create_doublespinbox("Rotation:", 0.0, 180.0, 0.0, l)
        self.translate_input = self.create_doublespinbox("Translation:", 0.0, 1.0, 0.1, l)
        self.scale_input = self.create_doublespinbox("Scale:", 0.0, 1.0, 0.5, l)
        self.shear_input = self.create_doublespinbox("Shear:", 0.0, 1.0, 0.0, l)
        self.mosaic_input = self.create_doublespinbox("Mosaic:", 0.0, 1.0, 1.0, l)
        self.mixup_input = self.create_doublespinbox("Mixup:", 0.0, 1.0, 0.0, l)
        self.copy_paste_input = self.create_doublespinbox("CopyPaste:", 0.0, 1.0, 0.0, l)
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(3)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(5)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 5: Post‑processing & Architecture
    def _init_page_five(self):
        p = QWidget(); l = QVBoxLayout()
        header = QLabel("Post‑processing & Architecture", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(header)
        self.conf_input = self.create_doublespinbox("Confidence:", 0.0, 1.0, 0.25, l)
        self.iou_input = self.create_doublespinbox("IoU NMS:", 0.0, 1.0, 0.45, l)
        self.max_det_input = self.create_spinbox("Max Det:", 1, 1000, 300, l)
        self.depth_input = self.create_doublespinbox("Depth Mul:", 0.0, 5.0, 0.33, l)
        self.width_input = self.create_doublespinbox("Width Mul:", 0.0, 5.0, 0.50, l)
        h = QHBoxLayout(); h.addWidget(QLabel("Anchors JSON:"))
        self.anchors_input = QLineEdit("[[12,16,19,36,40,28],[36,75,76,55,72,146],[142,110,192,243,459,401]]")
        h.addWidget(self.anchors_input); l.addLayout(h)
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(4)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(6)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 6: Output & Launch
    def _init_page_six(self):
        p = QWidget(); l = QVBoxLayout()
        header = QLabel("Output & Launch", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(header)
        self.output_label = QLabel("Output Dir: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(self.output_label)
        b = QPushButton("Browse Output Dir"); b.clicked.connect(self._log_action(self.select_output_dir, "Browse Output Dir")); l.addWidget(b)
        b = QPushButton("Start Training"); b.clicked.connect(self._log_action(self.start_training, "Start Training")); l.addWidget(b)
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(5)); l.addWidget(b)
        p.setLayout(l); self.stack.addWidget(p)

    # Helper to log actions (ignore any signal args)
    def _log_action(self, fn, msg):
        def wrapper(*args, **kwargs):
            logging.debug(msg)
            return fn()    # always call without passing on Qt args
        return wrapper

    # Parameter-change logging
    def _setup_param_change_logging(self):
        mapping = {
            "cache": self.cache_checkbox,
            "pin_memory": self.pinmemory_checkbox,
            "persistent_workers": self.persistent_checkbox,
            "prefetch_factor": self.prefetch_spinbox,
            "in_memory": self.inmemory_checkbox,
            "epochs": self.epochs_input,
            "imgsz": self.imgsz_input,
            "batch": self.batch_input,
            "device": self.device_input,
            "workers": self.workers_input,
            "name": self.name_input,
            "lr0": self.lr0_input,
            "lrf": self.lrf_input,
            "momentum": self.momentum_input,
            "weight_decay": self.weight_decay_input,
            "warmup_epochs": self.warmup_epochs_input,
            "warmup_momentum": self.warmup_momentum_input,
            "warmup_bias_lr": self.warmup_bias_lr_input,
            "box": self.box_input,
            "cls": self.cls_input,
            "dfl": self.dfl_input,
            "label_smoothing": self.label_smoothing_input,
            "anchor_t": self.anchor_t_input,
            "fl_gamma": self.fl_gamma_input,
            "hsv_h": self.hsv_h_input,
            "hsv_s": self.hsv_s_input,
            "hsv_v": self.hsv_v_input,
            "degrees": self.degrees_input,
            "translate": self.translate_input,
            "scale": self.scale_input,
            "shear": self.shear_input,
            "mosaic": self.mosaic_input,
            "mixup": self.mixup_input,
            "copy_paste": self.copy_paste_input,
            "conf": self.conf_input,
            "iou": self.iou_input,
            "max_det": self.max_det_input,
            "depth_multiple": self.depth_input,
            "width_multiple": self.width_input,
            "anchors": self.anchors_input
        }
        for name, w in mapping.items():
            if isinstance(w, QSpinBox) or isinstance(w, QDoubleSpinBox):
                w.valueChanged.connect(lambda v, n=name: logging.debug("Param %s → %s", n, v))
            elif isinstance(w, QComboBox):
                w.currentTextChanged.connect(lambda t, n=name: logging.debug("Param %s → %s", n, t))
            elif isinstance(w, QLineEdit):
                w.textChanged.connect(lambda t, n=name: logging.debug("Param %s → %s", n, t))

    # File/folder selectors
    @safe_slot
    def select_models(self, *_):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Models", "", "YOLO Models (*.pt *.yaml)")
        if paths:
            self.model_paths = paths
            self.model_label.setText("Models: " + ", ".join(os.path.basename(p) for p in paths))
            logging.info("Selected models: %s", paths)
        else:
            logging.info("Model selection canceled.")

    @safe_slot
    def select_dataset(self, *_):
        p = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if p:
            self.dataset_path = p
            self.dataset_path_label.setText(f"Dataset: {p}")
            logging.info("Dataset selected: %s", p)
        else:
            logging.info("Dataset selection canceled.")

    @safe_slot
    def select_train(self, *_):
        p = QFileDialog.getExistingDirectory(self, "Select Train Folder")
        if p:
            self.train_path = p
            self.train_path_label.setText(f"Train: {p}")
            logging.info("Train folder selected: %s", p)
        else:
            logging.info("Train selection canceled.")

    @safe_slot
    def select_val(self, *_):
        p = QFileDialog.getExistingDirectory(self, "Select Validation Folder")
        if p:
            self.val_path = p
            self.val_path_label.setText(f"Validation: {p}")
            logging.info("Validation folder selected: %s", p)
        else:
            logging.info("Validation selection canceled.")

    @safe_slot
    def select_output_dir(self, *_):
        p = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if p:
            self.output_dir = p
            self.output_label.setText(f"Output Dir: {p}")
            self._save_last_output_dir()
            logging.info("Output directory selected: %s", p)
        else:
            logging.info("Output directory selection canceled.")

    # Class management
    @safe_slot
    def add_class(self):
        name = self.class_input.text().strip()
        if name and name not in self.class_names.values():
            idx = max(self.class_names.keys(), default=-1) + 1
            self.class_names[idx] = name
            self.class_list.addItem(f"{idx}: {name}")
            self.class_input.clear()
            logging.info("Added class %d: %s", idx, name)

    @safe_slot
    def remove_class(self):
        item = self.class_list.currentItem()
        if not item:
            return
        idx = int(item.text().split(":")[0])
        name = self.class_names.pop(idx)
        self.class_list.takeItem(self.class_list.row(item))
        # Reindex
        self.class_names = {i: n for i, n in enumerate(self.class_names.values())}
        self.class_list.clear()
        for i, n in self.class_names.items():
            self.class_list.addItem(f"{i}: {n}")
        logging.info("Removed class %d: %s", idx, name)

    # Saving/loading settings
    def _save_last_output_dir(self):
        try:
            path = os.path.expanduser("~")
            with open(os.path.join(path, "last_output_dir.txt"), "w") as f:
                f.write(self.output_dir)
        except Exception as e:
            logging.warning("Failed to save last output dir: %s", e)

    def _load_last_output_dir(self):
        try:
            path = os.path.expanduser("~")
            fp = os.path.join(path, "last_output_dir.txt")
            if os.path.exists(fp):
                d = open(fp).read().strip()
                if os.path.isdir(d):
                    self.output_dir = d
                    self.output_label.setText(f"Output Dir: {d}")
        except Exception as e:
            logging.warning("Failed to load last output dir: %s", e)

    def _save_settings(self):
        if not self.output_dir:
            return
        os.makedirs(self.output_dir, exist_ok=True)
        settings = {
            "cache": self.cache_checkbox.isChecked(),
            "pin_memory": self.pinmemory_checkbox.isChecked(),
            "persistent_workers": self.persistent_checkbox.isChecked(),
            "prefetch_factor": self.prefetch_spinbox.value(),
            "in_memory": self.inmemory_checkbox.isChecked(),
            "augment": self.augment_checkbox.isChecked(),
            "model_paths": self.model_paths,
            "dataset_path": self.dataset_path,
            "train_path": self.train_path,
            "val_path": self.val_path,
            "classes": list(self.class_names.values()),
            "epochs": self.epochs_input.value(),
            "imgsz": int(self.imgsz_input.currentText()),
            "batch": self.batch_input.value(),
            "device": self.device_input.currentText(),
            "workers": self.workers_input.value(),
            "name": self.name_input.text(),
            "lr0": self.lr0_input.value(),
            "lrf": self.lrf_input.value(),
            "momentum": self.momentum_input.value(),
            "weight_decay": self.weight_decay_input.value(),
            "warmup_epochs": self.warmup_epochs_input.value(),
            "warmup_momentum": self.warmup_momentum_input.value(),
            "warmup_bias_lr": self.warmup_bias_lr_input.value(),
            "box": self.box_input.value(),
            "cls": self.cls_input.value(),
            "dfl": self.dfl_input.value(),
            "label_smoothing": self.label_smoothing_input.value(),
            "anchor_t": self.anchor_t_input.value(),
            "fl_gamma": self.fl_gamma_input.value(),
            "hsv_h": self.hsv_h_input.value(),
            "hsv_s": self.hsv_s_input.value(),
            "hsv_v": self.hsv_v_input.value(),
            "degrees": self.degrees_input.value(),
            "translate": self.translate_input.value(),
            "scale": self.scale_input.value(),
            "shear": self.shear_input.value(),
            "mosaic": self.mosaic_input.value(),
            "mixup": self.mixup_input.value(),
            "copy_paste": self.copy_paste_input.value(),
            "conf": self.conf_input.value(),
            "iou": self.iou_input.value(),
            "max_det": self.max_det_input.value(),
            "depth_multiple": self.depth_input.value(),
            "width_multiple": self.width_input.value(),
            "anchors": json.loads(self.anchors_input.text())
        }
        with open(os.path.join(self.output_dir, "settings.json"), "w") as f:
            json.dump(settings, f, indent=2)
        logging.info("Saved settings.json")

    def _load_settings(self):
        try:
            if not self.output_dir:
                return
            path = os.path.join(self.output_dir, "settings.json")
            if not os.path.exists(path):
                return
            s = json.load(open(path))
            # Populate all fields
            
            self.cache_checkbox.setChecked(s.get("cache", False))
            self.pinmemory_checkbox.setChecked(s.get("pin_memory", False))
            self.persistent_checkbox.setChecked(s.get("persistent_workers", False))
            self.prefetch_spinbox.setValue(s.get("prefetch_factor", 2))
            self.inmemory_checkbox.setChecked(s.get("in_memory", False))
            self.augment_checkbox.setChecked(s.get("augment", False))
            
            self.model_paths = s.get("model_paths", [])
            self.dataset_path = s.get("dataset_path")
            self.train_path = s.get("train_path")
            self.val_path = s.get("val_path")
            self.class_names = {i: n for i, n in enumerate(s.get("classes", []))}
            self.class_list.clear()
            for i, n in self.class_names.items():
                self.class_list.addItem(f"{i}: {n}")

            self.epochs_input.setValue(s.get("epochs", 300))
            self.imgsz_input.setCurrentText(str(s.get("imgsz", 640)))
            self.batch_input.setValue(s.get("batch", 16))
            self.device_input.setCurrentText(s.get("device", "cuda"))
            self.workers_input.setValue(s.get("workers", 8))
            self.name_input.setText(s.get("name", "exp"))

            self.lr0_input.setValue(s.get("lr0", 0.01))
            self.lrf_input.setValue(s.get("lrf", 0.01))
            self.momentum_input.setValue(s.get("momentum", 0.937))
            self.weight_decay_input.setValue(s.get("weight_decay", 0.0005))

            self.warmup_epochs_input.setValue(s.get("warmup_epochs", 3.0))
            self.warmup_momentum_input.setValue(s.get("warmup_momentum", 0.8))
            self.warmup_bias_lr_input.setValue(s.get("warmup_bias_lr", 0.1))

            self.box_input.setValue(s.get("box", 0.05))
            self.cls_input.setValue(s.get("cls", 0.5))
            self.dfl_input.setValue(s.get("dfl", 1.5))
            self.label_smoothing_input.setValue(s.get("label_smoothing", 0.0))

            self.hsv_h_input.setValue(s.get("hsv_h", 0.015))
            self.hsv_s_input.setValue(s.get("hsv_s", 0.7))
            self.hsv_v_input.setValue(s.get("hsv_v", 0.4))
            self.degrees_input.setValue(s.get("degrees", 0.0))
            self.translate_input.setValue(s.get("translate", 0.1))
            self.scale_input.setValue(s.get("scale", 0.5))
            self.shear_input.setValue(s.get("shear", 0.0))
            self.mosaic_input.setValue(s.get("mosaic", 1.0))
            self.mixup_input.setValue(s.get("mixup", 0.0))
            self.copy_paste_input.setValue(s.get("copy_paste", 0.0))

            self.conf_input.setValue(s.get("conf", 0.25))
            self.iou_input.setValue(s.get("iou", 0.45))
            self.max_det_input.setValue(s.get("max_det", 300))

            self.anchors_input.setText(json.dumps(s.get("anchors", [])))

            # --- Restore the top‐of‐page labels so saved paths show up ---
            if self.model_paths:
                self.model_label.setText(
                    "Models: " + ", ".join(os.path.basename(p) for p in self.model_paths)
                )
            if self.dataset_path:
                self.dataset_path_label.setText(f"Dataset: {self.dataset_path}")
            if self.train_path:
                self.train_path_label.setText(f"Train: {self.train_path}")
            if self.val_path:
                self.val_path_label.setText(f"Validation: {self.val_path}")
            if self.output_dir:
                self.output_label.setText(f"Output Dir: {self.output_dir}")

            logging.info("Loaded settings.json")
        except Exception as e:
            logging.warning("Failed to load settings: %s", e)

        # Clean shutdown with log save
    @safe_slot
    def closeEvent(self, event):
        # ——— Prompt to save logs ———
        reply = QMessageBox.question(
            self, "Exit", "Save GUI logs before quitting?",
            QMessageBox.StandardButton.Yes | 
            QMessageBox.StandardButton.No | 
            QMessageBox.StandardButton.Cancel
        )
        if reply == QMessageBox.StandardButton.Cancel:
            event.ignore()
            return
        if reply == QMessageBox.StandardButton.Yes:
            save_path, _ = QFileDialog.getSaveFileName(
                self, "Save Logs", "", "Text Files (*.txt)"
            )
            if save_path:
                try:
                    with open(app_log_file, "r", encoding="utf-8") as src, \
                        open(save_path, "w", encoding="utf-8") as dst:
                        dst.write(src.read())
                    logging.info("GUI logs saved to %s", save_path)
                except Exception as e:
                    QMessageBox.warning(self, "Error", f"Could not save logs: {e}")

        # ——— Terminate training processes if any are still running ———
        if hasattr(self, "training_processes"):
            for p in self.training_processes:
                if p.poll() is None:  # process is still running
                    logging.info("Terminating training process PID %s", p.pid)
                    try:
                        p.terminate()
                        p.wait(timeout=5)
                    except Exception as e:
                        logging.warning("Failed to terminate process PID %s: %s", p.pid, e)

        # ——— Save geometry & window state ———
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue(
            "windowState",
            Qt.WindowState.WindowMaximized.value
            if self.isMaximized()
            else Qt.WindowState.WindowNoState.value
        )

        # ——— Accept close ———
        event.accept()
        # Start training processes
    @safe_slot
    def start_training(self):
        import time, random

        # 1) Validate required inputs
        missing = []
        for attr, name in [
            (self.model_paths, "model files"),
            (self.dataset_path, "dataset folder"),
            (self.train_path, "train folder"),
            (self.val_path, "validation folder"),
            (self.class_names, "classes"),
            (self.output_dir, "output directory"),
        ]:
            if not attr:
                missing.append(name)
        if missing:
            QMessageBox.critical(self, "Error", f"Missing: {', '.join(missing)}")
            return

        # 2) Detect available GPUs (fallback to CPU if not found)
        try:
            n_gpus = torch.cuda.device_count()
            if n_gpus <= 1:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                    stderr=subprocess.DEVNULL
                ).decode().splitlines()
                n_gpus = max(n_gpus, len(out))
        except Exception:
            n_gpus = 0

        # 3) Rank GPUs by free VRAM
        gpu_ids = list(range(n_gpus))
        if n_gpus:
            torch.cuda.empty_cache()
            frees = []
            for i in gpu_ids:
                try:
                    f, _ = torch.cuda.mem_get_info(i)
                except Exception:
                    f = 0
                frees.append((f, i))
            frees.sort(reverse=True)
            gpu_ids = [i for _, i in frees]

        # 4) GPU assignment (round-robin)
        assignments = [
            gpu_ids[i % n_gpus] if n_gpus else None
            for i in range(len(self.model_paths))
        ]

        # 5) Save current settings
        self._save_settings()
        logging.info("Launching training jobs with slight delay between each...")

        # 6) Get current script path
        if getattr(sys, 'frozen', False):
            script = os.path.join(sys._MEIPASS, 'GUI_Code.exe')
        else:
            script = os.path.abspath(sys.argv[0])

        self.training_processes = []

        # 7) Launch training subprocesses
        for idx, model_path in enumerate(self.model_paths, start=1):
            if not model_path.endswith(".pt"):
                logging.warning("Skipping invalid model file: %s", model_path)
                continue

            gpu = assignments[idx - 1]
            device_str = f"cuda:{gpu}" if gpu is not None else "cpu"
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_model{idx}"
            out_dir = os.path.join(self.output_dir, f"output_model_{idx}")
            os.makedirs(out_dir, exist_ok=True)

            # Create dataset YAML
            yaml_path = os.path.join(out_dir, "config.yaml")
            with open(yaml_path, "w") as f:
                yaml.safe_dump({
                    "path": self.dataset_path,
                    "train": self.train_path,
                    "val": self.val_path,
                    "names": self.class_names
                }, f)

            # Create config JSON
            cfg = {
                "model_path": model_path,
                "yaml_path": yaml_path,
                "run_id": run_id,
                "log_path": os.path.join(out_dir, f"train_{run_id}.log"),
                "device": device_str,
                "cache": self.cache_checkbox.isChecked(),
                "pin_memory": self.pinmemory_checkbox.isChecked(),
                "persistent_workers": self.persistent_checkbox.isChecked(),
                "prefetch_factor": self.prefetch_spinbox.value(),
                "in_memory": self.inmemory_checkbox.isChecked(),
                "augment": self.augment_checkbox.isChecked(),
            }
            cfg_path = os.path.join(out_dir, "train_config.json")
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2)

            env = os.environ.copy()
            env["YOLO_CACHE_DIR"] = os.path.join(out_dir, "cache")

            # Now spawn process
            cmd = [sys.executable, script, "--train", cfg_path]
            try:
                p = subprocess.Popen(
                    cmd,
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                    env=env
                )
                self.training_processes.append(p)
                logging.info("Started training process: %s [device %s]", run_id, device_str)
            except Exception as e:
                logging.error("Failed to launch process for model %s: %s", model_path, e)

            # Random slight delay to stagger startup
            time.sleep(random.uniform(0.8, 1.5))

        logging.info("All training jobs launched.")
    
        # Helper widgets
    def create_spinbox(self, label, mn, mx, val, parent):
        h = QHBoxLayout(); h.addWidget(QLabel(label))
        sb = QSpinBox(); sb.setRange(mn, mx); sb.setValue(val); h.addWidget(sb)
        parent.addLayout(h); return sb

    def create_doublespinbox(self, label, mn, mx, val, parent):
        h = QHBoxLayout(); h.addWidget(QLabel(label))
        ds = QDoubleSpinBox(); ds.setDecimals(6); ds.setRange(mn, mx); ds.setValue(val)
        h.addWidget(ds); parent.addLayout(h); return ds

    def create_combobox(self, label, opts, idx, parent):
        h = QHBoxLayout(); h.addWidget(QLabel(label))
        cb = QComboBox(); cb.addItems(opts); cb.setCurrentIndex(idx); h.addWidget(cb)
        parent.addLayout(h); return cb

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()

    if "--train" in sys.argv:
        training_worker()
    else:
        import ctypes
        if sys.platform.startswith("win"):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("com.yourorg.yoloui")

        # 1) Construct the QApplication first
        app = QApplication(sys.argv)

        # 2) Then load your icon (now safe to create QPixmap)
        icon_path = resource_path("icon.ico")
        if not os.path.isfile(icon_path):
            logging.error("Icon file not found: %s", icon_path)
        icon = QIcon(icon_path)
        if icon.isNull():
            logging.error("Failed to load icon from %s", icon_path)
        app.setWindowIcon(icon) 
        
        window = YOLOTrainer()
        window.setWindowIcon(icon)
        window.show()
        
        sys.exit(app.exec())
