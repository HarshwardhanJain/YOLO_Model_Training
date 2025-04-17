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

# Optional: for CPU/RAM stats
try:
    import psutil
except ImportError:
    psutil = None

from PyQt6.QtCore import Qt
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
    # if bundled by PyInstaller, use the temp _MEIPASS folder
    if hasattr(sys, "_MEIPASS"):
        base_path = sys._MEIPASS
    else:
        # when running normally, base off the script’s location
        base_path = os.path.dirname(os.path.abspath(sys.argv[0]))
    return os.path.join(base_path, relative_path)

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
    # 1) Early flag check must use root logger, since run_logger doesn’t exist yet
    if "--train" not in sys.argv or len(sys.argv) < 3:
        logging.error("Missing --train flag or config path")
        sys.exit(1)

    # Load config
    config_path = sys.argv[2]
    with open(config_path, "r") as f:
        config = json.load(f)

    # Generate run_id & set up per‐run logger
    run_id = config.get("run_id", datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    log_path = config["log_path"]
    run_logger = logging.getLogger(f"run_{run_id}")
    run_logger.setLevel(logging.DEBUG)
    for h in list(run_logger.handlers):
        run_logger.removeHandler(h)
    rh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=5*1024*1024, backupCount=3, encoding='utf-8'
    )
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d [run:%(run_id)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    rh.setFormatter(fmt)
    run_logger.addHandler(rh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    run_logger.addHandler(ch)
    run_logger = logging.LoggerAdapter(run_logger, {"run_id": run_id})

    run_logger.info("Training worker started with config: %s", config_path)

    # 2) Resource stats at start
    if psutil:
        mem = psutil.virtual_memory()
        run_logger.debug("RAM total=%dMB used=%dMB",
                         mem.total//(1024*1024), mem.used//(1024*1024))
        run_logger.debug("CPU load: %s%%", psutil.cpu_percent(None))

    #  ──────────────── GPU SELECTION & PROBE ────────────────
    gpu_idx = None
    if torch.cuda.is_available():
        # If user asked for auto, pick the GPU with the most free memory
        if config.get("device", "").lower() == "auto":
            n_gpus = torch.cuda.device_count()
            best = max(range(n_gpus),
                       key=lambda i: torch.cuda.mem_get_info(i)[0])
            gpu_idx = best
            run_logger.debug("Auto‑selected GPU %d", gpu_idx)
        # Otherwise parse the user‑provided index (e.g. "cuda:1")
        elif config.get("device", "").startswith("cuda"):
            gpu_idx = int(config["device"].split(":")[1])

        if gpu_idx is not None:
            torch.cuda.set_device(gpu_idx)
            free, total = torch.cuda.mem_get_info(gpu_idx)
            run_logger.debug("GPU %d free=%dMB / total=%dMB",
                             gpu_idx, free//1024**2, total//1024**2)

            # 3) Abort early if too little free memory
            MIN_FREE = 200 * 1024**2  # 200 MB
            if free < MIN_FREE:
                run_logger.error("Insufficient GPU memory on device %d: only %dMB free",
                                 gpu_idx, free//1024**2)
                sys.exit(1)
    # ────────────────────────────────────────────────────────

    # Launch YOLO training with retry on OOM
    from ultralytics import YOLO
    model = YOLO(config["model_path"])

    valid_keys = {
        "epochs","imgsz","batch","device","name","workers",
        "lr0","lrf","momentum","weight_decay",
        "warmup_epochs","warmup_momentum","warmup_bias_lr",
        "box","cls","dfl","label_smoothing",
        "hsv_h","hsv_s","hsv_v","degrees","translate","scale","shear",
        "mosaic","mixup","copy_paste",
        "conf","iou","max_det"
    }
    params = {k: config[k] for k in valid_keys if k in config}
    run_logger.debug("YOLO.train params: %s", json.dumps(params, indent=2))

    project = os.path.join(os.path.dirname(config["yaml_path"]), "runs")
    name    = run_id

    def _do_train(batch_size):
        params["batch"] = batch_size
        return model.train(
            data=config["yaml_path"],
            project=project,
            name=name,
            exist_ok=True,
            optimizer="sgd",
            **params
        )

    try:
        _do_train(params.get("batch", 1))
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            new_bs = max(1, params["batch"] // 2)
            run_logger.warning("OOM—retrying with batch_size=%d", new_bs)
            _do_train(new_bs)
        else:
            raise

    run_logger.info("Training completed successfully.")

    # Final resource stats
    if torch.cuda.is_available() and gpu_idx is not None:
        free, total = torch.cuda.mem_get_info(gpu_idx)
        run_logger.debug("GPU %d final free=%dMB / total=%dMB",
                         gpu_idx, free//1024**2, total//1024**2)
    if psutil:
        mem = psutil.virtual_memory()
        run_logger.debug("RAM used after training: %dMB", mem.used//(1024*1024))

    sys.exit(0)

    # 4) Launch YOLO training with retry on OOM
    from ultralytics import YOLO
    model = YOLO(config["model_path"])
    valid_keys = {
        "epochs","imgsz","batch","device","name","workers",
        "lr0","lrf","momentum","weight_decay",
        "warmup_epochs","warmup_momentum","warmup_bias_lr",
        "box","cls","dfl","label_smoothing",
        "hsv_h","hsv_s","hsv_v","degrees","translate","scale","shear",
        "mosaic","mixup","copy_paste",
        "conf","iou","max_det"
    }
    params = {k: config[k] for k in valid_keys if k in config}

    run_logger.debug("YOLO.train params: %s", json.dumps(params, indent=2))
    project = os.path.join(os.path.dirname(config["yaml_path"]), "runs")
    name    = run_id

    def _do_train(batch_size):
        params["batch"] = batch_size
        return model.train(
            data=config["yaml_path"],
            project=project,
            name=name,
            exist_ok=True,
            optimizer="sgd",
            **params
        )

    try:
        _do_train(params.get("batch", 1))
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            # retry once at half batch size
            torch.cuda.empty_cache()
            new_bs = max(1, params["batch"] // 2)
            run_logger.warning("OOM—retrying with batch_size=%d", new_bs)
            _do_train(new_bs)
        else:
            raise

    run_logger.info("Training completed successfully.")

    # Final resource stats
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        run_logger.debug("GPU memory after train free=%dMB / total=%dMB",
                         free//1024**2, total//1024**2)
    if psutil:
        mem = psutil.virtual_memory()
        run_logger.debug("RAM used after training: %dMB", mem.used//(1024*1024))

    sys.exit(0)

# ---------------- Main GUI Application ----------------
class YOLOTrainer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Training UI")
        self.setGeometry(100, 100, 600, 800)
        self.setWindowIcon(QIcon(resource_path("icon.ico")))

        # State
        self.model_paths = []
        self.dataset_path = None
        self.train_path = None
        self.val_path = None
        self.class_names = {}
        self.output_dir = None

        # Stacked pages
        self.stack = QStackedWidget()
        layout = QVBoxLayout()
        layout.addWidget(self.stack)
        self.setLayout(layout)

        # Build pages
        self._build_pages()

        # Log param changes
        self._setup_param_change_logging()

        # Load last settings
        self._load_last_output_dir()
        self._load_settings()

        self.stack.setCurrentIndex(0)

    # Build all six pages
    def _build_pages(self):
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

    # Page 1: Data & Experiment Setup
    def _init_page_one(self):
        p = QWidget(); l = QVBoxLayout()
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
        # Nav
        nav = QHBoxLayout(); nav.addStretch()
        bnav = QPushButton("Next"); bnav.clicked.connect(lambda: self.go_to_page(1)); nav.addWidget(bnav)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 2: Optimizer & LR Schedule
    def _init_page_two(self):
        p = QWidget(); l = QVBoxLayout()
        self.lr0_input = self.create_doublespinbox("Initial LR:", 1e-6, 1.0, 0.01, l)
        self.lrf_input = self.create_doublespinbox("Final LR Factor:", 0.0, 1.0, 0.01, l)
        self.momentum_input = self.create_doublespinbox("Momentum:", 0.0, 1.0, 0.937, l)
        self.weight_decay_input = self.create_doublespinbox("Weight Decay:", 0.0, 1.0, 0.0005, l)
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(0)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(2)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 3: Warmup & Loss Gains
    def _init_page_three(self):
        p = QWidget(); l = QVBoxLayout()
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
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(1)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(3)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 4: Data Augmentation
    def _init_page_four(self):
        p = QWidget(); l = QVBoxLayout()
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
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(2)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(4)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 5: Post‑processing & Architecture
    def _init_page_five(self):
        p = QWidget(); l = QVBoxLayout()
        self.conf_input = self.create_doublespinbox("Confidence:", 0.0, 1.0, 0.25, l)
        self.iou_input = self.create_doublespinbox("IoU NMS:", 0.0, 1.0, 0.45, l)
        self.max_det_input = self.create_spinbox("Max Det:", 1, 1000, 300, l)
        self.depth_input = self.create_doublespinbox("Depth Mul:", 0.0, 5.0, 0.33, l)
        self.width_input = self.create_doublespinbox("Width Mul:", 0.0, 5.0, 0.50, l)
        h = QHBoxLayout(); h.addWidget(QLabel("Anchors JSON:"))
        self.anchors_input = QLineEdit("[[12,16,19,36,40,28],[36,75,76,55,72,146],[142,110,192,243,459,401]]")
        h.addWidget(self.anchors_input); l.addLayout(h)
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(3)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(5)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 6: Output & Launch
    def _init_page_six(self):
        p = QWidget(); l = QVBoxLayout()
        self.output_label = QLabel("Output Dir: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(self.output_label)
        b = QPushButton("Browse Output Dir"); b.clicked.connect(self._log_action(self.select_output_dir, "Browse Output Dir")); l.addWidget(b)
        b = QPushButton("Start Training"); b.clicked.connect(self._log_action(self.start_training, "Start Training")); l.addWidget(b)
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(4)); l.addWidget(b)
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
    def select_models(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Models", "", "YOLO Models (*.pt *.yaml)")
        if paths:
            self.model_paths = paths
            self.model_label.setText("Models: " + ", ".join(os.path.basename(p) for p in paths))
            logging.info("Selected models: %s", paths)
        else:
            logging.info("Model selection canceled.")

    @safe_slot
    def select_dataset(self):
        p = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if p:
            self.dataset_path = p
            self.dataset_path_label.setText(f"Dataset: {p}")
            logging.info("Dataset selected: %s", p)
        else:
            logging.info("Dataset selection canceled.")

    @safe_slot
    def select_train(self):
        p = QFileDialog.getExistingDirectory(self, "Select Train Folder")
        if p:
            self.train_path = p
            self.train_path_label.setText(f"Train: {p}")
            logging.info("Train folder selected: %s", p)
        else:
            logging.info("Train selection canceled.")

    @safe_slot
    def select_val(self):
        p = QFileDialog.getExistingDirectory(self, "Select Validation Folder")
        if p:
            self.val_path = p
            self.val_path_label.setText(f"Validation: {p}")
            logging.info("Validation folder selected: %s", p)
        else:
            logging.info("Validation selection canceled.")

    @safe_slot
    def select_output_dir(self):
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
    def closeEvent(self, event):
        reply = QMessageBox.question(
            self, "Exit", "Save GUI logs before quitting?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel
        )
        if reply == QMessageBox.StandardButton.Cancel:
            event.ignore()
            return
        if reply == QMessageBox.StandardButton.Yes:
            save_path, _ = QFileDialog.getSaveFileName(self, "Save Logs", "", "Text Files (*.txt)")
            if save_path:
                try:
                    with open(app_log_file, "r", encoding="utf-8") as src, open(save_path, "w", encoding="utf-8") as dst:
                        dst.write(src.read())
                    logging.info("GUI logs saved to %s", save_path)
                except Exception as e:
                    QMessageBox.warning(self, "Error", f"Could not save logs: {e}")
        event.accept()

    # Start training processes
    @safe_slot
    def start_training(self):
        missing = []
        if not self.model_paths: missing.append("model files")
        if not self.dataset_path: missing.append("dataset folder")
        if not self.train_path: missing.append("train folder")
        if not self.val_path: missing.append("validation folder")
        if not self.class_names: missing.append("classes")
        if not self.output_dir: missing.append("output directory")
        if missing:
            logging.error("Validation failed, missing: %s", missing)
            QMessageBox.critical(self, "Error", f"Missing: {', '.join(missing)}")
            return

        self._save_settings()
        logging.info("Launching training jobs...")

        for i, model_path in enumerate(self.model_paths, start=1):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            run_id = f"{timestamp}_model{i}"
            out = os.path.join(self.output_dir, f"output_model_{i}")
            os.makedirs(out, exist_ok=True)

            yaml_path = os.path.join(out, "config.yaml")
            with open(yaml_path, "w") as f:
                yaml.safe_dump({
                    "path": self.dataset_path,
                    "train": self.train_path,
                    "val": self.val_path,
                    "names": self.class_names
                }, f)
            logging.debug("Wrote data YAML for %s:\n%s", run_id, open(yaml_path).read())

            cfg = {
                "model_path": model_path,
                "yaml_path": yaml_path,
                "run_id": run_id,
                "log_path": os.path.join(out, f"train_{run_id}.log"),
                "epochs": self.epochs_input.value(),
                "imgsz": int(self.imgsz_input.currentText()),
                "batch": self.batch_input.value(),
                "device": (f"cuda:{(i-1) % torch.cuda.device_count()}"
                           if self.device_input.currentText()=="cuda" and torch.cuda.is_available()
                           else "cpu"),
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
            cfg_path = os.path.join(out, "train_config.json")
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2)
            logging.debug("Wrote config JSON for %s:\n%s", run_id, json.dumps(cfg, indent=2))

            # Make sure we invoke *this* GUI script again, passing the --train flag
            script_path = os.path.abspath(sys.argv[0])
            cmd = [sys.executable, script_path, "--train", cfg_path]
            logging.info("Spawning training [%s]: %s", run_id, cmd)
            subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)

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
        # 1) Create the app
        app = QApplication(sys.argv)

        # 2) Set the global icon (so even the taskbar/dock shows it)
        app.setWindowIcon(QIcon(resource_path("icon.ico")))

        # 3) Then create & show your main window
        window = YOLOTrainer()
        window.show()
        sys.exit(app.exec())
