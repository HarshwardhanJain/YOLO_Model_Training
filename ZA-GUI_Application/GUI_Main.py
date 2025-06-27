# GUI_Code.py

import os
import sys
import json
import time
import yaml
import logging
import logging.handlers
import subprocess
import torch
import traceback
from datetime import datetime
from torch.utils.data import Dataset
from PyQt6.QtWidgets import QCheckBox

from PyQt6.QtCore import Qt, QSettings
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QStackedWidget,
    QHBoxLayout, QMessageBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView
)
from PyQt6.QtGui import QIcon, QCloseEvent

os.environ["YOLO_IGNORE_PERSISTENT_CACHE_ERRORS"] = "1"

import psutil
# ---------------- Global Configurations ----------------

class ClassesWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(0, 0, 0, 0)

        # Header & Add button
        h = QHBoxLayout()
        h.addWidget(QLabel("Classes (edit, add, or remove as needed):", alignment=Qt.AlignmentFlag.AlignLeft))
        self.add_btn = QPushButton("Add Class")
        self.add_btn.clicked.connect(self.add_class_row)
        h.addStretch()
        h.addWidget(self.add_btn)
        layout.addLayout(h)

        # Table setup
        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["Index", "Class Name", "Weight", "Oversample", "Delete"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.SelectedClicked)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self.table)

    def add_class_row(self, name="", weight="1.0", oversample="1.0"):
        idx = self.table.rowCount()
        self.table.insertRow(idx)

        # Index cell (read-only)
        idx_item = QTableWidgetItem(str(idx+1))
        idx_item.setFlags(idx_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(idx, 0, idx_item)

        # Class Name cell
        name_item = QTableWidgetItem(name)
        self.table.setItem(idx, 1, name_item)

        # Weight cell
        w_item = QTableWidgetItem(str(weight))
        self.table.setItem(idx, 2, w_item)

        # Oversample cell
        o_item = QTableWidgetItem(str(oversample))
        self.table.setItem(idx, 3, o_item)

        # Delete button cell
        del_btn = QPushButton("🗑️")
        del_btn.clicked.connect(lambda: self.remove_class_row(idx))
        self.table.setCellWidget(idx, 4, del_btn)

    def remove_class_row(self, row):
        self.table.removeRow(row)
        self.update_indexes()

    def update_indexes(self):
        for i in range(self.table.rowCount()):
            idx_item = QTableWidgetItem(str(i+1))
            idx_item.setFlags(idx_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 0, idx_item)
            # Update delete button callback
            del_btn = QPushButton("🗑️")
            del_btn.clicked.connect(lambda _, row=i: self.remove_class_row(row))
            self.table.setCellWidget(i, 4, del_btn)

    def get_classes(self):
        """Return all classes as a list of dicts"""
        out = []
        for i in range(self.table.rowCount()):
            out.append({
                "index": i+1,
                "name": self.table.item(i, 1).text(),
                "weight": float(self.table.item(i, 2).text()),
                "oversample": float(self.table.item(i, 3).text())
            })
        return out
    
    def clear(self):
        self.table.setRowCount(0)

    def set_classes(self, class_list):
        self.clear()
        for entry in class_list:
            self.add_class_row(
                entry.get("name", ""),
                entry.get("weight", 1.0),
                entry.get("oversample", 1.0),
            )

# Ensures all spawned python/cmd child processes are killed cleanly at shutdown
def kill_process_tree(pid):
    try:
        parent = psutil.Process(pid)
        # Get all descendants, including the parent
        descendants = parent.children(recursive=True) + [parent]
        for proc in descendants:
            try:
                proc.kill()
            except Exception as e:
                logging.warning(f"Could not kill PID {proc.pid}: {e}")
    except Exception as e:
        logging.warning(f"Failed to kill process tree for PID {pid}: {e}")

# ---------------- Helper for resource paths ----------------
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS  # PyInstaller puts resources here
    except AttributeError:
        base_path = os.path.dirname(__file__)
    return os.path.join(base_path, relative_path)

# ---------------- GUI Logging Setup ----------------
base_path = os.path.dirname(sys.executable if getattr(sys, 'frozen', False) else __file__)
app_log_dir = os.path.join(base_path, "logs")
os.makedirs(app_log_dir, exist_ok=True)
app_log_file = os.path.join(app_log_dir, "app_gui.log")

gui_handler = logging.handlers.RotatingFileHandler(
    app_log_file, mode="w", maxBytes=5*1024*1024, backupCount=3, encoding='utf-8'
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

def setup_worker_logging(log_path):
    import logging
    import sys

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # Remove existing handlers to prevent duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d [Worker] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File handler (append mode)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Stream handler (CMD output)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

# ---------------- Training Worker ----------------
def training_worker():
    print("[!] training_worker() started", flush=True)
    try:
        import os, sys, json, logging, torch, traceback
        from datetime import datetime
        from torch.utils.data import DataLoader

        print(f"[Worker] Arguments received: {sys.argv}", flush=True)

        # Step 1: Parse arguments
        try:
            if "--train" not in sys.argv:
                raise RuntimeError("Missing '--train' argument! Usage: GUI_Code.exe --train CONFIG_PATH.json")

            config_index = sys.argv.index("--train") + 1
            config_path = sys.argv[config_index]

            if not os.path.isfile(config_path):
                raise FileNotFoundError(f"Config file not found: {config_path}")

        except Exception as e:
            # Save to crash log
            with open("crash_log.txt", "w") as f:
                f.write("[EARLY CRASH] Training process failed to start:\n")
                f.write(traceback.format_exc())
            print("Early fatal error occurred. See crash_log.txt", flush=True)
            sys.exit(1)

        if not os.path.isfile(config_path):
            print(f"Error: Config file not found: {config_path}", flush=True)
            sys.exit(1)

        print(f"[Worker] Loading training config: {config_path}", flush=True)

        # Step 2: Load configuration JSON
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
                class_info = config.get("classes", [])
                class_weights = [entry.get("weight", 1.0) for entry in class_info]
                class_oversample = [entry.get("oversample", 1.0) for entry in class_info]
                num_classes = len(class_info)
        except Exception as e:
            print(f"Failed to load JSON config: {e}", flush=True)
            sys.exit(1)

        run_id = config.get("run_id", datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        output_dir = os.path.dirname(config_path)

        # Step 3: Setup logging
        os.makedirs(output_dir, exist_ok=True)
        worker_log_path = config.get("log_path", os.path.join(output_dir, f"worker_{run_id}.log"))
        setup_worker_logging(worker_log_path)

        logging.info("Worker started with config: %s", config_path)

        # Step 4: Setup device (GPU / CPU)
        device_str = config.get("device", "cpu")
        if device_str.startswith("cuda") and torch.cuda.is_available():
            # Accept "cuda" as alias for "cuda:0"
            if device_str == "cuda":
                gpu_idx = 0
            elif ":" in device_str:
                try:
                    gpu_idx = int(device_str.split(":", 1)[1])
                except Exception:
                    gpu_idx = 0
            else:
                gpu_idx = 0
            try:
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

        # Step 6: Split settings into Training vs DataLoader
        dataloader_args = {
            "batch_size": config.get("batch", 1),
            "num_workers": config.get("workers", 1),
            "pin_memory": config.get("pin_memory", False),
            "persistent_workers": config.get("persistent_workers", False),
        }

        # Only include prefetch_factor if multiprocessing is used
        if config.get("in_memory", False):
            dataloader_args["num_workers"] = 0
        else:
            dataloader_args["num_workers"] = config.get("workers", 1)
            dataloader_args["prefetch_factor"] = config.get("prefetch_factor", 2)

        if dataloader_args.get("num_workers", 1) == 0:
            dataloader_args.pop("prefetch_factor", None)  # remove if it exists
            dataloader_args["persistent_workers"] = False

        valid_yolo_keys = {
            "epochs", "imgsz", "batch", "device", "name", "workers",
            "lr0", "lrf", "momentum", "weight_decay",
            "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
            "box", "cls", "dfl", "label_smoothing",
            "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
            "mosaic", "mixup", "copy_paste", "conf", "iou", "max_det",
            "depth_multiple", "width_multiple", "anchors"
        }
        invalid_runtime_keys = {"depth_multiple", "width_multiple", "anchors"}
        yolo_params = {
            k: config[k]
            for k in valid_yolo_keys if k in config and k not in invalid_runtime_keys
        }
        yolo_params["device"] = device_str

        logging.debug("YOLO training parameters: %s", yolo_params)
        logging.debug("Dataloader parameters: %s", dataloader_args)

        # Step 7: Training
        try:
            if config.get("in_memory", False):
                logging.info("Using in-memory dataset for training.")
                dataloader_args["num_workers"] = 0
                logging.info("Forcing num_workers = 0 for InMemoryDataset")

                from InMemory_Dataset import InMemoryDataset
                dataset = InMemoryDataset(config["yaml_path"], class_info=config.get("classes", []), augment=config.get("augment", False))
                loader = DataLoader(
                    dataset,
                    **dataloader_args
                )

                model.train(
                    data=config["yaml_path"],
                    project=project,
                    exist_ok=True,
                    optimizer="sgd",
                    name=name,
                    **{k: v for k, v in yolo_params.items() if k != "name"}
                )
            else:
                logging.info("Using on-disk dataloader (from yaml).")

            model.train(
                data=config["yaml_path"],
                project=project,
                exist_ok=True,
                optimizer="sgd",
                **{k: v for k, v in yolo_params.items() if k != "name"},
                name=name  # pass explicitly here
            )

        except Exception:
            logging.error("Training failed:\n%s", traceback.format_exc())
            sys.exit(1)

        # Step 8: Final resource report
        logging.info("Training completed successfully.")

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            logging.info("GPU memory after training: free %dMB / total %dMB", free // 1024**2, total // 1024**2)

        try:
            import psutil
            mem = psutil.virtual_memory()
            logging.info("RAM used after training: %dMB", mem.used // (1024 * 1024))
        except ImportError:
            pass

        sys.exit(0)
    except Exception as e:
        import traceback
        print("==== EXCEPTION OCCURRED ====")
        print(traceback.format_exc())
        crash_log_path = os.path.join(os.path.dirname(sys.argv[0]), "fatal_crash.log")
        try:
            crash_log_path = config.get("crash_log_path", crash_log_path)
        except Exception:
            pass
        with open(crash_log_path, "w") as f:
            f.write(traceback.format_exc())
        input("Press Enter to exit...")  # Keeps CMD open to read error
        sys.exit(1)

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

        # ——— Load last model type index from home (default 0) ———
        self.last_model_type_index = 0
        try:
            settings_fp = os.path.join(os.path.expanduser("~"), "last_model_type_index.txt")
            if os.path.exists(settings_fp):
                with open(settings_fp) as f:
                    idx = int(f.read().strip())
                    if 0 <= idx <= 1:
                        self.last_model_type_index = idx
        except Exception:
            pass

        # ——— Build stacked pages ———
        self.stack = QStackedWidget()
        layout = QVBoxLayout(self)
        layout.addWidget(self.stack)
        self._build_pages()
        self._setup_param_change_logging()
        self._load_last_output_dir()
        self._load_settings()

        self._setup_logging()

        self.stack.setCurrentIndex(1)

    def _setup_logging(self):
        # Use the selected output_dir if available, else fallback to executable/code location
        log_dir = os.path.join(self.output_dir, "logs") if self.output_dir else os.path.join(os.path.dirname(sys.executable if getattr(sys, 'frozen', False) else __file__), "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.app_log_file = os.path.join(log_dir, "app_gui.log")
        self.crash_log_file = os.path.join(log_dir, "crash_global.log")

        # Remove any old handlers to avoid duplicate logs
        root_logger = logging.getLogger()
        if root_logger.hasHandlers():
            root_logger.handlers.clear()

        gui_handler = logging.handlers.RotatingFileHandler(
            app_log_file, mode="w", maxBytes=5*1024*1024, backupCount=3, encoding='utf-8'
        )
        
        gui_formatter = logging.Formatter(
            "%(asctime)s.%(msecs)03d [GUI] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        gui_handler.setFormatter(gui_formatter)
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(gui_handler)
        root_logger.addHandler(logging.StreamHandler(sys.stdout))
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

    def _on_model_type_changed(self):
        is_yaml = self.model_type_combo.currentIndex() == 1  # 0 = .pt, 1 = .yaml
        self.model_paths = []
        self.model_label.setText("Selected Model: Not selected")
        logging.info("Switched to: %s", "From Scratch (.yaml)" if is_yaml else "Pretrained model (.pt)")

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

    def _handle_inmemory_toggle(self, checked: bool):
        self.workers_input.setDisabled(checked)
        self.pinmemory_checkbox.setDisabled(checked)
        self.persistent_checkbox.setDisabled(checked)
        self.prefetch_spinbox.setDisabled(checked)
        self.cache_checkbox.setDisabled(checked)  # ← Add this line

        msg = "Disabled because In-Memory Dataset is enabled (forces workers=0)"
        if checked:
            self.workers_input.setToolTip(msg)
            self.pinmemory_checkbox.setToolTip(msg)
            self.persistent_checkbox.setToolTip(msg)
            self.prefetch_spinbox.setToolTip(msg)
            self.cache_checkbox.setToolTip(msg)  # ← Optional: Add tooltip
        else:
            self.workers_input.setToolTip("")
            self.pinmemory_checkbox.setToolTip("")
            self.persistent_checkbox.setToolTip("")
            self.prefetch_spinbox.setToolTip("")
            self.cache_checkbox.setToolTip("")

        if hasattr(self, "inmemory_note_label"):
            self.inmemory_note_label.setVisible(checked)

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
        self.inmemory_checkbox.toggled.connect(self._handle_inmemory_toggle)
        l.addWidget(self.inmemory_checkbox)

        self.inmemory_note_label = QLabel("Disables worker-related options to prevent crashes.")
        self.inmemory_note_label.setStyleSheet("color: gray; font-size: 10pt; font-style: italic;")
        l.addWidget(self.inmemory_note_label)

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

        # Model Type Dropdown
        self.model_type_combo = QComboBox()
        self.model_type_combo.addItems(["Pretrained (.pt)", "From Scratch (.yaml)"])
        self.model_type_combo.setCurrentIndex(getattr(self, "last_model_type_index", 0))
        self.model_type_combo.currentIndexChanged.connect(self._on_model_type_changed)
        l.addWidget(QLabel("Model Type:"))
        l.addWidget(self.model_type_combo)

        # Browse Model Button and Label
        self.model_label = QLabel("Selected Model: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
        l.addWidget(self.model_label)
        self.browse_button = QPushButton("Browse Models")
        self.browse_button.clicked.connect(self._log_action(self.select_models, "Browse Models"))
        l.addWidget(self.browse_button)

        # Dataset/train/val
        for attr, text, handler in [
            ("dataset_path", "Select Dataset", self.select_dataset),
            ("train_path", "Select Train", self.select_train),
            ("val_path", "Select Validation", self.select_val)
        ]:
            lbl = QLabel(f"{text}: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
            setattr(self, f"{attr}_label", lbl)
            l.addWidget(lbl)
            btn = QPushButton(text); btn.clicked.connect(self._log_action(handler, text)); l.addWidget(btn)

        # Classes Table (Index, Name, Weight, Oversample)
        self.classes_widget = ClassesWidget()
        l.addWidget(self.classes_widget)

        # Basic Training Inputs
        self.epochs_input = self.create_spinbox("Epochs:", 1, 999, 300, l)
        self.imgsz_input = self.create_combobox("Image Size:", ["320", "416", "512", "640", "1280"], 3, l)
        self.batch_input = self.create_spinbox("Batch Size:", 1, 999, 16, l)
        self.device_input = self.create_combobox("Device:", ["cuda", "cpu"], 0, l)
        self.workers_input = self.create_spinbox("Workers:", 1, 999, 8, l)
        hname = QHBoxLayout(); hname.addWidget(QLabel("Experiment Name:"))
        self.name_input = QLineEdit("exp"); hname.addWidget(self.name_input); l.addLayout(hname)

        self._handle_inmemory_toggle(self.inmemory_checkbox.isChecked())

        # Navigation
        nav = QHBoxLayout()
        bprev = QPushButton("Prev"); bprev.clicked.connect(lambda: self.go_to_page(0)); nav.addWidget(bprev)
        nav.addStretch()
        bnav = QPushButton("Next"); bnav.clicked.connect(lambda: self.go_to_page(2)); nav.addWidget(bnav)
        l.addLayout(nav)
        p.setLayout(l)
        self.stack.addWidget(p)

        # Trigger initial model type update
        self._on_model_type_changed()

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
        
        nav = QHBoxLayout()
        bprev = QPushButton("Prev")
        bprev.clicked.connect(lambda: self.go_to_page(5))
        nav.addWidget(bprev)

        nav.addStretch()

        bnext = QPushButton("Next")
        bnext.clicked.connect(lambda: self.go_to_page(0))  # Go to Page 0
        nav.addWidget(bnext)

        l.addLayout(nav)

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
        is_yaml = self.model_type_combo.currentIndex() == 1  # 0 = .pt, 1 = .yaml
        if is_yaml:
            # Allow selection of one or more YAML files
            paths, _ = QFileDialog.getOpenFileNames(self, "Select YAML Models", "", "YOLO Model YAML (*.yaml)")
        else:
            # Allow selection of one or more PT files
            paths, _ = QFileDialog.getOpenFileNames(self, "Select .pt Models", "", "YOLO Models (*.pt)")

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
        # Save model type index to home for persistence
        try:
            settings_fp = os.path.join(os.path.expanduser("~"), "last_model_type_index.txt")
            with open(settings_fp, "w") as f:
                f.write(str(self.model_type_combo.currentIndex()))
        except Exception as e:
            logging.warning("Failed to save last_model_type_index: %s", e)

        if not self.output_dir:
            return
        import tempfile  # Keep this inside the method for clarity

        os.makedirs(self.output_dir, exist_ok=True)
        settings = {
            "cache": self.cache_checkbox.isChecked(),
            "pin_memory": self.pinmemory_checkbox.isChecked(),
            "persistent_workers": self.persistent_checkbox.isChecked(),
            "prefetch_factor": self.prefetch_spinbox.value(),
            "in_memory": self.inmemory_checkbox.isChecked(),
            "augment": self.augment_checkbox.isChecked(),
            "scratch_mode": self.model_type_combo.currentText().endswith("yaml"),
            "model_paths": self.model_paths,
            "dataset_path": self.dataset_path,
            "train_path": self.train_path,
            "val_path": self.val_path,
            "classes": self.classes_widget.get_classes(),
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
            "anchors": json.loads(self.anchors_input.text()),
            "last_model_type_index": self.model_type_combo.currentIndex(),
        }

        settings_path = os.path.join(self.output_dir, "settings.json")
        for attempt in range(3):
            try:
                # Write to a temp file first
                with tempfile.NamedTemporaryFile("w", delete=False, dir=self.output_dir, encoding="utf-8") as tmpfile:
                    json.dump(settings, tmpfile, indent=2)
                    tmpname = tmpfile.name
                # Atomically replace
                os.replace(tmpname, settings_path)
                logging.info("Saved settings.json")
                break
            except Exception as e:
                logging.warning(f"Failed to save settings.json (Attempt {attempt+1}): {e}")
                time.sleep(0.5)
        else:
            QMessageBox.critical(self, "Error", "Failed to save settings after multiple attempts.")

    def _load_settings(self):
        try:
            if not self.output_dir:
                return
            path = os.path.join(self.output_dir, "settings.json")
            if not os.path.exists(path):
                return
            s = json.load(open(path))
            if not isinstance(s, dict):
                logging.warning("Settings file corrupted. Resetting to empty config.")
                s = {}
            self.pinmemory_checkbox.setChecked(s.get("pin_memory", False))
            self.persistent_checkbox.setChecked(s.get("persistent_workers", False))
            self.prefetch_spinbox.setValue(s.get("prefetch_factor", 2))
            self.inmemory_checkbox.setChecked(s.get("in_memory", False))
            self.augment_checkbox.setChecked(s.get("augment", False))
            if "last_model_type_index" in s:
                self.model_type_combo.setCurrentIndex(s["last_model_type_index"])

            self.model_paths = s.get("model_paths", [])
            self.dataset_path = s.get("dataset_path")
            self.train_path = s.get("train_path")
            self.val_path = s.get("val_path")
            # handle both list (legacy) and dict
            self.classes_widget.set_classes(s.get("classes", []))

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

            self.depth_input.setValue(s.get("depth_multiple", 0.33))
            self.width_input.setValue(s.get("width_multiple", 0.50))
            self.anchors_input.setText(json.dumps(s.get("anchors", [])))

            if self.model_paths:
                self.model_label.setText("Models: " + ", ".join(os.path.basename(p) for p in self.model_paths))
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
    def closeEvent(self, event: QCloseEvent):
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
                    with open(self.app_log_file, "r", encoding="utf-8") as src, \
                        open(save_path, "w", encoding="utf-8") as dst:
                        dst.write(src.read())
                    logging.info("GUI logs saved to %s", save_path)
                except Exception as e:
                    QMessageBox.warning(self, "Error", f"Could not save logs: {e}")

        # Terminate training processes if any are still running
        if hasattr(self, "training_processes"):
            for p in self.training_processes:
                if p.poll() is None:
                    logging.info("Killing process tree for PID %s", p.pid)
                    try:
                        kill_process_tree(p.pid)
                    except Exception as e:
                        logging.warning("Failed to kill process tree PID %s: %s", p.pid, e)
            # Now close log handles
            if hasattr(self, "training_log_handles"):
                for log_file_handle in self.training_log_handles:
                    try:
                        log_file_handle.close()
                    except Exception:
                        pass
                self.training_log_handles = []
        else:
            logging.info("No training processes to terminate.")
        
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

    def get_unique_log_path(self, directory, base_name="train", extension=".log"):
        i = 1
        while True:
            path = os.path.join(directory, f"{base_name}_{i}{extension}")
            if not os.path.exists(path):
                return path
            i += 1

    @safe_slot
    def start_training(self):
        import time
        import random

        # Step 1: Validate required inputs
        missing = []
        for attr, name in [
            (self.model_paths, "model files"),
            (self.dataset_path, "dataset folder"),
            (self.train_path, "train folder"),
            (self.val_path, "validation folder"),
            (self.classes_widget.get_classes(), "classes"),
            (self.output_dir, "output directory"),
        ]:
            if not attr:
                missing.append(name)
        if missing:
            QMessageBox.critical(self, "Error", f"Missing: {', '.join(missing)}")
            return

        # Step 2: Detect available GPUs robustly (works on any machine)
        def get_gpu_count():
            n_gpus = torch.cuda.device_count()
            if n_gpus <= 0:
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                        stderr=subprocess.DEVNULL
                    ).decode().splitlines()
                    n_gpus = max(n_gpus, len(out))
                except Exception:
                    n_gpus = 0
            return n_gpus

        n_gpus = get_gpu_count()
        gpu_ids = list(range(n_gpus))

        # --- Smart VRAM-aware GPU assignment --- #
        import re
        def get_gpu_vram_status():
            """Returns a list of tuples: (gpu_index, free_MB, total_MB)"""
            import subprocess
            try:
                result = subprocess.check_output(
                    ['nvidia-smi', '--query-gpu=memory.free,memory.total', '--format=csv,noheader,nounits'],
                    encoding='utf-8'
                )
                status = []
                for idx, line in enumerate(result.strip().split('\n')):
                    free, total = map(int, re.findall(r'\d+', line))
                    status.append((idx, free, total))
                return status
            except Exception:
                n_gpus = torch.cuda.device_count()
                return [(i, 0, 0) for i in range(n_gpus)]

        gpu_status = get_gpu_vram_status()  # [(gpu_idx, free_MB, total_MB), ...]
        shadow_vram_free = {idx: free for idx, free, total in gpu_status}

        # Step 3: Save current GUI settings
        self._save_settings()

        # --- Warning: Light Augmentation + Data Augmentation both enabled ---
        if self.inmemory_checkbox.isChecked() and self.augment_checkbox.isChecked():
            # Check if any YOLO augment params are non-zero
            yolo_aug_params = [
                self.hsv_h_input.value(),
                self.hsv_s_input.value(),
                self.hsv_v_input.value(),
                self.degrees_input.value(),
                self.translate_input.value(),
                self.scale_input.value(),
                self.shear_input.value(),
                self.mosaic_input.value(),
                self.mixup_input.value(),
                self.copy_paste_input.value()
            ]
            if any(p > 0 for p in yolo_aug_params):
                logging.warning("Both Light Augmentation (RAM) and YOLO Augmentations are enabled. This may lead to over-augmentation.")
                QMessageBox.warning(self, "Warning",
                    "Both 'Light Augmentation' (RAM only) and YOLO's data augmentations are enabled.\n"
                    "This may cause excessive transformation of images.\n\n"
                    "You can disable one of them in the settings if needed."
                )

        # Step 4: Load back saved settings for reuse
        settings_path = os.path.join(self.output_dir, "settings.json")
        with open(settings_path, "r") as f:
            base_settings = json.load(f)

        device_str = self.device_input.currentText()

        # Step 5: Get current script path
        if getattr(sys, 'frozen', False):
            # When running as EXE
            script = sys.executable
        else:
            # When running as .py script
            script = os.path.abspath(sys.argv[0])

        self.training_processes = []

        # Step 6: Launch one process per model
        for idx, model_path in enumerate(self.model_paths, start=1):
            out_dir = os.path.join(self.output_dir, f"output_model_{idx}")
            os.makedirs(out_dir, exist_ok=True)
            logs_dir = os.path.join(out_dir, "logs")
            os.makedirs(logs_dir, exist_ok=True)

            if n_gpus:
                # Assign to GPU with max free VRAM (after current allocations)
                best_gpu = max(shadow_vram_free, key=lambda k: shadow_vram_free[k])
                assigned_gpu = best_gpu
                # Reserve an estimated amount of VRAM for this job (tune as needed)
                shadow_vram_free[best_gpu] -= 12000  # MB reserved per job, adjust as needed
            else:
                assigned_gpu = None

            logging.info(f"Model {model_path} assigned to GPU {assigned_gpu} (estimated free after assign: {shadow_vram_free[assigned_gpu]} MB)")

            is_yaml = self.model_type_combo.currentText().endswith("yaml")
            if is_yaml:
                model_path_name = os.path.basename(model_path)
                yaml_model_name = os.path.splitext(model_path_name)[0]
                model_path_full = model_path
                model_name = yaml_model_name
            else:
                model_path_full = model_path
                model_name = os.path.splitext(os.path.basename(model_path))[0]

            run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{model_name}"
            log_path = self.get_unique_log_path(logs_dir, base_name=f"train_{model_name}", extension=".log")

            yaml_path = os.path.join(out_dir, "config.yaml")
            with open(yaml_path, "w") as f:
                yaml.safe_dump({
                    "path": self.dataset_path,
                    "train": self.train_path,
                    "val": self.val_path,
                    "names": [c["name"] for c in self.classes_widget.get_classes()]
                }, f)

            cfg = base_settings.copy()
            cfg.update({
                "model_path": model_path_full,
                "yaml_path": yaml_path,
                "run_id": run_id,
                "log_path": log_path,
                "crash_log_path": os.path.join(logs_dir, "crash.log"),
                "device": "cuda:0" if assigned_gpu is not None else "cpu",
                "model_name": model_name,
                "classes": self.classes_widget.get_classes()
            })
            # Force dataloader settings for in-memory
            if self.inmemory_checkbox.isChecked():
                cfg["workers"] = 0
                cfg["pin_memory"] = False
                cfg["persistent_workers"] = False
                cfg["prefetch_factor"] = 2

                # Optionally show info popup once per training
                if not hasattr(self, "_inmemory_warned") or not self._inmemory_warned:
                    QMessageBox.information(
                        self,
                        "Info: Ultralytics Limitation",
                        "Ultralytics YOLO's official training API will still load images from disk. "
                        "The 'In-Memory Dataset' option only sets workers=0 to avoid crashes. "
                        "Full in-memory loading is only used with custom training scripts."
                    )
                    self._inmemory_warned = True
            cfg_path = os.path.join(out_dir, "train_config.json")
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2)

            env = os.environ.copy()
            env["YOLO_CACHE_DIR"] = os.path.join(out_dir, "cache")
            if assigned_gpu is not None and n_gpus > 0:
                env["CUDA_VISIBLE_DEVICES"] = str(assigned_gpu)
                # Do NOT set PYTORCH_CUDA_ALLOC_CONF with device_fraction (causes error in PyTorch >= 2.x)
                env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""
                env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
                os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

            # Step 9: Launch subprocess in new CMD window
            cmd_str = f'"{sys.executable}" "{script}" --train "{cfg_path}"'
            logging.info("Launching subprocess: %s", cmd_str)
            try:
                logging.info("sys.executable = %s", sys.executable)
                logging.info("script = %s", script)
                if not os.path.exists(script):
                    logging.error("Script does not exist at path: %s", script)
                
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        script,
                        "--train",
                        cfg_path
                    ],
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                    env=env
                )
                logging.info("Process started with PID %s", p.pid)
                self.training_processes.append(p)
                logging.info("Started training process: %s [device %s]", run_id, device_str)
            except Exception as e:
                logging.error("Failed to launch process for model %s: %s", model_path, e)

            time.sleep(random.uniform(0.8, 1.5))  # Stagger process launch

        logging.info("All training jobs launched.")

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()

    # Global crash log for the main process (not per-run)
    base_path = os.path.dirname(sys.executable if getattr(sys, 'frozen', False) else __file__)
    main_log_dir = os.path.join(base_path, "logs")
    os.makedirs(main_log_dir, exist_ok=True)
    main_crash_log_file = os.path.join(main_log_dir, "crash_global.log")

    with open(main_crash_log_file, "w") as f:
        f.write(f"Arguments: {sys.argv}\n")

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
