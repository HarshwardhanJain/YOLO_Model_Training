# main.py

import os
import sys
import json
import time
import yaml
import logging
import logging.handlers
import subprocess
import torch
from datetime import datetime
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton,
    QFileDialog, QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit,
    QStackedWidget, QHBoxLayout, QMessageBox, QCheckBox, QSizePolicy
)
from PyQt6.QtGui import QIcon, QCloseEvent
from PyQt6.QtCore import Qt, QSettings

from widgets.ClassesWidget import ClassesWidget
from widgets.ResumeWidget import ResumeWidget
from utils.process_utils import kill_process_tree, resource_path, safe_slot
from trainer.training_worker import training_worker
import shutil
import re
import platform
import torch

def selectable_label(*args, **kwargs):
    label = QLabel(*args, **kwargs)
    label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
    )
    return label

def extract_yolo_model_version(model_path):
    base = os.path.basename(model_path)
    match = re.search(r'(yolov\d+[a-z]*)', base, re.IGNORECASE)
    if match:
        return match.group(1)
    else:
        return os.path.splitext(base)[0]

os.environ["YOLO_IGNORE_PERSISTENT_CACHE_ERRORS"] = "1"

class YOLOTrainer(QWidget):
    def __init__(self):
        super().__init__()
        # ——— Basic window setup ———
        self.setWindowTitle("YOLO Training UI")
        self.setGeometry(100, 100, 600, 800)
        icon_path = resource_path(r"icon.ico")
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
            self.app_log_file, mode="w", maxBytes=5*1024*1024, backupCount=3, encoding='utf-8'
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
        h = QHBoxLayout(); h.addWidget(selectable_label(label))
        sb = QSpinBox(); sb.setRange(mn, mx); sb.setValue(val); h.addWidget(sb)
        parent.addLayout(h); return sb

    def create_doublespinbox(self, label, mn, mx, val, parent):
        h = QHBoxLayout(); h.addWidget(selectable_label(label))
        ds = QDoubleSpinBox(); ds.setDecimals(6); ds.setRange(mn, mx); ds.setValue(val)
        h.addWidget(ds); parent.addLayout(h); return ds

    def create_combobox(self, label, opts, idx, parent):
        h = QHBoxLayout(); h.addWidget(selectable_label(label))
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

    def create_header(self, text):
        header = selectable_label(text, alignment=Qt.AlignmentFlag.AlignCenter)
        font = header.font()
        font.setPointSize(20)
        font.setBold(True)
        header.setFont(font)
        return header

    def _init_page_zero(self):
        p = QWidget()
        l = QVBoxLayout()
        l.setSpacing(6)  # Reduce general vertical spacing
        l.setContentsMargins(12, 8, 12, 8)  # Tighter margins

        header = self.create_header("Advanced Data Loading Options")
        l.addWidget(header)

        for cb in [
            ("cache_checkbox", "Enable Dataset Cache"),
            ("pinmemory_checkbox", "Use Pin Memory"),
            ("persistent_checkbox", "Persistent Workers")
        ]:
            checkbox = QCheckBox(cb[1])
            setattr(self, cb[0], checkbox)
            l.addWidget(checkbox)

        pf_h = QHBoxLayout()
        self.prefetch_label = selectable_label("Prefetch Factor:")
        pf_h.addWidget(self.prefetch_label)
        self.prefetch_spinbox = QSpinBox()
        self.prefetch_spinbox.setRange(1, 10)
        self.prefetch_spinbox.setValue(2)
        pf_h.addWidget(self.prefetch_spinbox)
        pf_h.setSpacing(4)
        l.addLayout(pf_h)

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

    def update_class_columns_enabled(self):
        self.classes_widget.set_weights_column_enabled(self.use_weights_checkbox.isChecked())
        self.classes_widget.set_oversample_column_enabled(self.use_oversample_checkbox.isChecked())

    # Page 1: Data & Experiment Setup
    def _init_page_one(self):
        p = QWidget(); l = QVBoxLayout()
        header = self.create_header("Data & Experiment Setup")
        l.addWidget(header)

        # Model Type Dropdown
        self.model_type_combo = QComboBox()
        self.model_type_combo.addItems(["Pretrained (.pt)", "From Scratch (.yaml)"])
        self.model_type_combo.setCurrentIndex(getattr(self, "last_model_type_index", 0))
        self.model_type_combo.currentIndexChanged.connect(self._on_model_type_changed)
        l.addWidget(selectable_label("Model Type:"))
        l.addWidget(self.model_type_combo)

        # Browse Model Button and Label
        self.model_label = selectable_label("Selected Model: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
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
            lbl = selectable_label(f"{text}: Not selected", alignment=Qt.AlignmentFlag.AlignCenter)
            setattr(self, f"{attr}_label", lbl)
            l.addWidget(lbl)
            btn = QPushButton(text); btn.clicked.connect(self._log_action(handler, text)); l.addWidget(btn)

        # Classes Table (Index, Name, Weight, Oversample)
        self.classes_widget = ClassesWidget()
        l.addWidget(self.classes_widget)

        # Add toggles for using custom weights and oversample
        h = QHBoxLayout()
        h.addWidget(selectable_label("Use custom class weights:"))
        self.use_weights_checkbox = QCheckBox()
        self.use_weights_checkbox.setChecked(True)
        h.addWidget(self.use_weights_checkbox)

        h.addWidget(selectable_label("Use custom oversample factors:"))
        self.use_oversample_checkbox = QCheckBox()
        self.use_oversample_checkbox.setChecked(True)
        h.addWidget(self.use_oversample_checkbox)
        h.addStretch()
        l.addLayout(h)

        self.use_weights_checkbox.stateChanged.connect(self.update_class_columns_enabled)
        self.use_oversample_checkbox.stateChanged.connect(self.update_class_columns_enabled)

        # Basic Training Inputs
        self.epochs_input = self.create_spinbox("Epochs (epochs):", 1, 999, 300, l)
        self.imgsz_input = self.create_combobox("Image Size (imgsz):", ["512", "608", "640", "672", "704", "736", "768", "800"], 2, l)
        self.batch_input = self.create_spinbox("Batch Size (batch):", 1, 999, 16, l)

        self.device_input = self.create_combobox("Device (device):", self.get_device_list(), 1 if torch.cuda.is_available() else 0, l)

        self.refresh_devices_btn = QPushButton("Refresh Devices")
        self.refresh_devices_btn.clicked.connect(self.refresh_devices)
        l.addWidget(self.refresh_devices_btn)

        self.workers_input = self.create_spinbox("Workers (workers):", 1, 999, 8, l)
        hname = QHBoxLayout(); hname.addWidget(selectable_label("Experiment Name (name):"))
        self.name_input = QLineEdit("exp"); hname.addWidget(self.name_input); l.addLayout(hname)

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

        self.update_class_columns_enabled()

    # Page 2: Optimizer & LR Schedule
    def _init_page_two(self):
        p = QWidget(); l = QVBoxLayout()
        header = self.create_header("Optimizer & LR Schedule")
        l.addWidget(header)
        
        self.optimizer_input = self.create_combobox("Optimizer (optimizer):", ["sgd", "adam", "adamw", "rmsprop"], 0, l)
        self.lr0_input = self.create_doublespinbox("Initial LR (lr0):", 1e-6, 1.0, 0.01, l)
        self.lrf_input = self.create_doublespinbox("Final LR Factor (lrf):", 0.0, 1.0, 0.01, l)
        self.momentum_input = self.create_doublespinbox("Momentum (momentum):", 0.0, 1.0, 0.937, l)
        self.weight_decay_input = self.create_doublespinbox("Weight Decay (weight_decay):", 0.0, 1.0, 0.0005, l)
        self.patience_input = self.create_spinbox("Patience (patience):", 1, 100, 5, l)
        
        self.cos_lr_checkbox = QCheckBox("Enable Cosine LR Schedule (cos_lr)")
        self.ema_checkbox = QCheckBox("Enable Exponential Moving Average (ema)")
        l.addWidget(self.cos_lr_checkbox)
        l.addWidget(self.ema_checkbox)
        
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(1)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(3)); nav.addWidget(b)
        l.addLayout(nav)
        
        p.setLayout(l); self.stack.addWidget(p)

        self.optimizer_input.currentTextChanged.connect(self.on_optimizer_changed)
        # Also call once to set initial state
        self.on_optimizer_changed(self.optimizer_input.currentText())


    def on_optimizer_changed(self, text):
        # If optimizer is Adam, AdamW, or RMSprop, disable (gray out) the momentum box
        if text.lower() in ["adam", "adamw", "rmsprop"]:
            self.momentum_input.setEnabled(False)
            self.momentum_input.setStyleSheet("color: gray;")
        else:
            self.momentum_input.setEnabled(True)
            self.momentum_input.setStyleSheet("")

    # Page 3: Warmup & Loss Gains
    def _init_page_three(self):
        p = QWidget(); l = QVBoxLayout()
        header = self.create_header("Warmup & Loss Gains")
        l.addWidget(header)

        self.warmup_epochs_input = self.create_doublespinbox("Warmup Epochs (warmup_epochs):", 0.0, 10.0, 3.0, l)
        self.warmup_momentum_input = self.create_doublespinbox("Warmup Momentum (warmup_momentum):", 0.0, 1.0, 0.8, l)
        self.warmup_bias_lr_input = self.create_doublespinbox("Warmup Bias LR (warmup_bias_lr):", 0.0, 1.0, 0.1, l)
        self.box_input = self.create_doublespinbox("Box Loss Gain (box):", 0.0, 1.0, 0.05, l)
        self.cls_input = self.create_doublespinbox("Class Loss Gain (cls):", 0.0, 1.0, 0.5, l)
        self.dfl_input = self.create_doublespinbox("DFL Gain (dfl):", 0.0, 5.0, 1.5, l)
        self.label_smoothing_input = self.create_doublespinbox("Label Smoothing (label_smoothing):", 0.0, 1.0, 0.0, l)

        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(2)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(4)); nav.addWidget(b)
        l.addLayout(nav)
        p.setLayout(l); self.stack.addWidget(p)

    # Page 4: Data Augmentation
    def _init_page_four(self):
        p = QWidget(); l = QVBoxLayout()
        header = self.create_header("Data Augmentation")
        l.addWidget(header)

        self.use_augmentation_checkbox = QCheckBox("Enable YOLO Data Augmentation (in-training)")
        self.use_augmentation_checkbox.setChecked(True)
        l.addWidget(self.use_augmentation_checkbox)

        self.hsv_h_input = self.create_doublespinbox("Hue Augment (hsv_h):", 0.0, 1.0, 0.015, l)
        self.hsv_s_input = self.create_doublespinbox("Sat Augment (hsv_s):", 0.0, 1.0, 0.7, l)
        self.hsv_v_input = self.create_doublespinbox("Val Augment (hsv_v):", 0.0, 1.0, 0.4, l)
        self.degrees_input = self.create_doublespinbox("Rotation (degrees):", 0.0, 180.0, 0.0, l)
        self.translate_input = self.create_doublespinbox("Translation (translate):", 0.0, 1.0, 0.1, l)
        self.scale_input = self.create_doublespinbox("Scale (scale):", 0.0, 1.0, 0.5, l)
        self.shear_input = self.create_doublespinbox("Shear (shear):", 0.0, 1.0, 0.0, l)
        self.mosaic_input = self.create_doublespinbox("Mosaic (mosaic):", 0.0, 1.0, 1.0, l)
        self.mixup_input = self.create_doublespinbox("Mixup (mixup):", 0.0, 1.0, 0.0, l)
        self.copy_paste_input = self.create_doublespinbox("CopyPaste (copy_paste):", 0.0, 1.0, 0.0, l)
        
        nav = QHBoxLayout()
        b = QPushButton("Prev"); b.clicked.connect(lambda: self.go_to_page(3)); nav.addWidget(b)
        nav.addStretch()
        b = QPushButton("Next"); b.clicked.connect(lambda: self.go_to_page(5)); nav.addWidget(b)
        l.addLayout(nav)
        
        p.setLayout(l); self.stack.addWidget(p)

        self.use_augmentation_checkbox.toggled.connect(self.on_use_augmentation_changed)        
        self.on_use_augmentation_changed(self.use_augmentation_checkbox.isChecked())

    def on_use_augmentation_changed(self, checked):
        # List all augmentation inputs
        aug_inputs = [
            self.hsv_h_input, self.hsv_s_input, self.hsv_v_input,
            self.degrees_input, self.translate_input, self.scale_input,
            self.shear_input, self.mosaic_input, self.mixup_input,
            self.copy_paste_input
        ]
        for inp in aug_inputs:
            inp.setEnabled(checked)

    # Page 5: Post‑processing & Architecture
    def _init_page_five(self):
        p = QWidget(); l = QVBoxLayout()
        header = self.create_header("Post‑processing & Architecture")
        l.addWidget(header)
        self.conf_input = self.create_doublespinbox("Confidence (conf):", 0.0, 1.0, 0.25, l)
        self.iou_input = self.create_doublespinbox("IoU NMS (iou):", 0.0, 1.0, 0.45, l)
        self.max_det_input = self.create_spinbox("Max Det (max_det):", 1, 1000, 300, l)
        self.depth_input = self.create_doublespinbox("Depth Mul (depth_multiple):", 0.0, 5.0, 0.33, l)
        self.width_input = self.create_doublespinbox("Width Mul (width_multiple):", 0.0, 5.0, 0.50, l)

        h = QHBoxLayout(); h.addWidget(selectable_label("Anchors JSON (anchors):"))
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
        p = QWidget()
        l = QVBoxLayout()
        l.setSpacing(6)
        l.setContentsMargins(12, 8, 12, 8)

        header = self.create_header("Output & Launch")
        l.addWidget(header)

        self.output_dir_bar = QLineEdit()
        self.output_dir_bar.setReadOnly(True)
        self.output_dir_bar.setPlaceholderText("Output Dir: Not selected")
        self.output_dir_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.output_dir_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        l.addWidget(self.output_dir_bar)

        b = QPushButton("Browse Output Dir")
        b.clicked.connect(self._log_action(self.select_output_dir, "Browse Output Dir"))
        l.addWidget(b)

        resume_h = QHBoxLayout()
        self.resume_widget = ResumeWidget()
        self.resume_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        resume_h.addWidget(self.resume_widget)
        resume_h.addStretch()
        l.addLayout(resume_h)

        gpu_vbox = QVBoxLayout()
        gpu_vbox.setSpacing(6)

        self.use_all_gpus_checkbox = QCheckBox("Use ALL available GPUs (Distributed/DP: DDP on Linux, DataParallel on Windows)")
        gpu_vbox.addWidget(self.use_all_gpus_checkbox)

        self.gpu_mode_label = selectable_label(
            "(Linux: DDP [fast, true multi-process]. Windows: DataParallel [slower, works].)"
        )
        self.gpu_mode_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        gpu_vbox.addWidget(self.gpu_mode_label)

        l.addLayout(gpu_vbox)
        l.addSpacing(6)

        self.use_all_gpus_checkbox.stateChanged.connect(self.update_gpu_mode_label)
        self.device_input.currentTextChanged.connect(self.update_gpu_mode_label)
        self.update_gpu_mode_label()

        b = QPushButton("Start Training")
        b.clicked.connect(self._log_action(self.start_training, "Start Training"))
        l.addWidget(b)

        b_clean = QPushButton("Clean All Cache")
        b_clean.clicked.connect(self._log_action(self.clean_cache, "Clean All Cache"))
        l.addWidget(b_clean)

        b_restore = QPushButton("Restore Settings from Backup")
        b_restore.setToolTip("Restore settings.json from the last backup (settings_backup.json)")
        b_restore.clicked.connect(lambda: self._on_restore_backup_clicked())
        l.addWidget(b_restore)

        nav = QHBoxLayout()
        bprev = QPushButton("Prev")
        bprev.clicked.connect(lambda: self.go_to_page(5))
        nav.addWidget(bprev)
        nav.addStretch()
        bnext = QPushButton("Next")
        bnext.clicked.connect(lambda: self.go_to_page(0))
        nav.addWidget(bnext)
        l.addLayout(nav)

        p.setLayout(l)
        self.stack.addWidget(p)

    def _on_restore_backup_clicked(self):
        reply = QMessageBox.question(
            self, "Restore Settings",
            "This will overwrite your current settings.json with settings_backup.json. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.restore_settings_from_backup()
            QMessageBox.information(self, "Restore Complete", "Restored settings from backup.")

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
            "patience": self.patience_input,
            "optimizer": self.optimizer_input,
            "cos_lr": self.cos_lr_checkbox,
            "ema": self.ema_checkbox,
            "warmup_epochs": self.warmup_epochs_input,
            "warmup_momentum": self.warmup_momentum_input,
            "warmup_bias_lr": self.warmup_bias_lr_input,
            "box": self.box_input,
            "cls": self.cls_input,
            "dfl": self.dfl_input,
            "label_smoothing": self.label_smoothing_input,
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
            self.resume_widget.reset(p)
            self.output_dir_bar.setText(p)
            self.output_dir_bar.setEnabled(True)
            self._save_last_output_dir()
            logging.info("Output directory selected: %s", p)
        else:
            self.output_dir_bar.setText("")
            self.output_dir_bar.setPlaceholderText("Output Dir: Not selected")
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
                    self.output_dir_bar.setText(d)
                    self.output_dir_bar.setEnabled(bool(self.output_dir))
        except Exception as e:
            logging.warning("Failed to load last output dir: %s", e)

    def _save_settings(self):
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
            # Page 0
            "cache": self.cache_checkbox.isChecked(),
            "pin_memory": self.pinmemory_checkbox.isChecked(),
            "persistent_workers": self.persistent_checkbox.isChecked(),
            "prefetch_factor": self.prefetch_spinbox.value(),
            # Page 1
            # scratch_mode is True if "From Scratch (.yaml)" is selected in model type dropdown
            "scratch_mode": self.model_type_combo.currentIndex() == 1,
            "model_paths": self.model_paths,
            "dataset_path": self.dataset_path,
            "train_path": self.train_path,
            "val_path": self.val_path,
            "classes": self.classes_widget.get_classes(),
            "use_class_weights": self.use_weights_checkbox.isChecked(),
            "use_oversample_factors": self.use_oversample_checkbox.isChecked(),
            "epochs": self.epochs_input.value(),
            "imgsz": int(self.imgsz_input.currentText()),
            "batch": self.batch_input.value(),
            "device": self.device_input.currentText(),
            "workers": self.workers_input.value(),
            "name": self.name_input.text(),
            # Page 2
            "lr0": self.lr0_input.value(),
            "lrf": self.lrf_input.value(),
            "momentum": self.momentum_input.value(),
            "weight_decay": self.weight_decay_input.value(),
            "patience": self.patience_input.value(),
            "optimizer": self.optimizer_input.currentText(),
            "cos_lr": self.cos_lr_checkbox.isChecked(),
            "ema": self.ema_checkbox.isChecked(),
            # Page 3
            "warmup_epochs": self.warmup_epochs_input.value(),
            "warmup_momentum": self.warmup_momentum_input.value(),
            "warmup_bias_lr": self.warmup_bias_lr_input.value(),
            "box": self.box_input.value(),
            "cls": self.cls_input.value(),
            "dfl": self.dfl_input.value(),
            "label_smoothing": self.label_smoothing_input.value(),
            # Page 4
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
            # Page 5
            "conf": self.conf_input.value(),
            "iou": self.iou_input.value(),
            "max_det": self.max_det_input.value(),
            "depth_multiple": self.depth_input.value(),
            "width_multiple": self.width_input.value(),
            "anchors": json.loads(self.anchors_input.text()),
            # Page 6
            "last_model_type_index": self.model_type_combo.currentIndex(),
            "resume_checked": self.resume_widget.is_checked(),
            "resume_path": self.resume_widget.get_resume_path()
        }

        settings_path = os.path.join(self.output_dir, "settings.json")
        backup_path = os.path.join(self.output_dir, "settings_backup.json")
        import tempfile

        for attempt in range(3):
            try:
                if os.path.exists(settings_path):
                    try:
                        shutil.copyfile(settings_path, backup_path)
                        logging.info("Backed up previous settings.json to settings_backup.json")
                    except Exception as e:
                        logging.warning(f"Failed to backup previous settings.json: {e}")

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

    def restore_settings_from_backup(self):
        backup_path = os.path.join(self.output_dir, "settings_backup.json")
        settings_path = os.path.join(self.output_dir, "settings.json")
        if os.path.exists(backup_path):
            try:
                import shutil
                shutil.copyfile(backup_path, settings_path)
                logging.info("Restored settings.json from backup.")
                self._load_settings()
            except Exception as e:
                logging.warning(f"Failed to restore settings from backup: {e}")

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

            # --- PAGE 0 ---
            self.cache_checkbox.setChecked(s.get("cache", False))
            self.pinmemory_checkbox.setChecked(s.get("pin_memory", False))
            self.persistent_checkbox.setChecked(s.get("persistent_workers", False))
            self.prefetch_spinbox.setValue(s.get("prefetch_factor", 2))

            # --- PAGE 1 ---
            if "last_model_type_index" in s:
                self.model_type_combo.setCurrentIndex(s["last_model_type_index"])
            self.model_paths = s.get("model_paths", [])
            self.dataset_path = s.get("dataset_path")
            self.train_path = s.get("train_path")
            self.val_path = s.get("val_path")
            self.classes_widget.set_classes(s.get("classes", []))
            self.use_weights_checkbox.setChecked(s.get("use_class_weights", True))
            self.use_oversample_checkbox.setChecked(s.get("use_oversample_factors", True))
            self.epochs_input.setValue(s.get("epochs", 300))
            self.imgsz_input.setCurrentText(str(s.get("imgsz", 640)))
            self.batch_input.setValue(s.get("batch", 16))
            self.device_input.setCurrentText(s.get("device", "cuda"))
            self.workers_input.setValue(s.get("workers", 8))
            self.name_input.setText(s.get("name", "exp"))

            # --- PAGE 2 ---
            self.lr0_input.setValue(s.get("lr0", 0.01))
            self.lrf_input.setValue(s.get("lrf", 0.01))
            self.momentum_input.setValue(s.get("momentum", 0.937))
            self.weight_decay_input.setValue(s.get("weight_decay", 0.0005))
            self.patience_input.setValue(s.get("patience", 5))
            self.optimizer_input.setCurrentText(s.get("optimizer", "sgd"))
            self.cos_lr_checkbox.setChecked(s.get("cos_lr", False))
            self.ema_checkbox.setChecked(s.get("ema", False))

            # --- PAGE 3 ---
            self.warmup_epochs_input.setValue(s.get("warmup_epochs", 3.0))
            self.warmup_momentum_input.setValue(s.get("warmup_momentum", 0.8))
            self.warmup_bias_lr_input.setValue(s.get("warmup_bias_lr", 0.1))
            self.box_input.setValue(s.get("box", 0.05))
            self.cls_input.setValue(s.get("cls", 0.5))
            self.dfl_input.setValue(s.get("dfl", 1.5))
            self.label_smoothing_input.setValue(s.get("label_smoothing", 0.0))

            # --- PAGE 4 ---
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

            # --- PAGE 5 ---
            self.conf_input.setValue(s.get("conf", 0.25))
            self.iou_input.setValue(s.get("iou", 0.45))
            self.max_det_input.setValue(s.get("max_det", 300))
            self.depth_input.setValue(s.get("depth_multiple", 0.33))
            self.width_input.setValue(s.get("width_multiple", 0.50))
            self.anchors_input.setText(json.dumps(s.get("anchors", [])))

            # --- PAGE 6 ---
            if self.model_paths:
                self.model_label.setText("Models: " + ", ".join(os.path.basename(p) for p in self.model_paths))
            if self.dataset_path:
                self.dataset_path_label.setText(f"Dataset: {self.dataset_path}")
            if self.train_path:
                self.train_path_label.setText(f"Train: {self.train_path}")
            if self.val_path:
                self.val_path_label.setText(f"Validation: {self.val_path}")
            if self.output_dir:
                self.output_dir_bar.setText(self.output_dir)
                self.output_dir_bar.setEnabled(bool(self.output_dir))

            # Resume widget
            self.resume_widget.set_checked(s.get("resume_checked", False))
            self.resume_widget.set_resume_path(s.get("resume_path", ""))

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
    
    def get_device_list(self):
        import torch
        n_gpus = torch.cuda.device_count()
        device_list = ["cpu"]
        if n_gpus > 0:
            device_list += [f"cuda:{i}" for i in range(n_gpus)]
        return device_list
    
    def refresh_devices(self):
        devices = self.get_device_list()
        current = self.device_input.currentText()
        self.device_input.clear()
        self.device_input.addItems(devices)
        if current in devices:
            self.device_input.setCurrentText(current)
        else:
            self.device_input.setCurrentIndex(0)
        logging.info("Device list refreshed: %s", devices)

    def update_gpu_mode_label(self):
        use_all_gpus = self.use_all_gpus_checkbox.isChecked()
        num_gpus = torch.cuda.device_count()
        os_is_windows = platform.system().lower().startswith("win")
        if use_all_gpus and num_gpus > 1:
            if os_is_windows:
                self.gpu_mode_label.setText("Multi-GPU: DataParallel (Windows only, slower)")
            else:
                self.gpu_mode_label.setText("Multi-GPU: DDP (Linux recommended, fastest)")
        else:
            self.gpu_mode_label.setText("Multi-GPU: OFF (Single GPU or CPU mode)")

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
        device_str = self.device_input.currentText()

        # Step 3: Save current GUI settings
        self._save_settings()

        # Step 4: Load back saved settings for reuse
        settings_path = os.path.join(self.output_dir, "settings.json")
        with open(settings_path, "r") as f:
            base_settings = json.load(f)

        resume_enabled = self.resume_widget.is_checked()
        resume_path = self.resume_widget.get_resume_path()

        if resume_enabled and not resume_path:
            QMessageBox.critical(self, "Error", "Resume is checked but no resume path is selected! Please click Browse and select the previous checkpoint file.")
            return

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
            ddp_mode = False
            if resume_enabled:
                # Resume training with selected resume_path checkpoint file
                run_folder = os.path.dirname(resume_path)
                yaml_path = os.path.join(run_folder, "config.yaml")
                logs_dir = os.path.join(run_folder, "logs")
                os.makedirs(logs_dir, exist_ok=True)
                log_path = os.path.join(logs_dir, "train.log")

                # Update train_config.json for resume
                cfg_path = os.path.join(run_folder, "train_config.json")
                if not os.path.isfile(cfg_path):
                    # If no train_config.json, create a minimal one for resuming
                    cfg = base_settings.copy()
                    cfg.update({
                        "model_path": model_path,
                        "yaml_path": yaml_path,
                        "log_path": log_path,
                        "crash_log_path": os.path.join(logs_dir, "crash.log"),
                        "device": device_str,
                        "resume": True,
                        "resume_checked": True,
                        "resume_path": resume_path,
                    })

                    use_all_gpus = self.use_all_gpus_checkbox.isChecked()
                    num_gpus = torch.cuda.device_count()
                    os_is_windows = platform.system().lower().startswith("win")
                    if use_all_gpus and num_gpus > 1:
                        if os_is_windows:
                            cfg["use_dataparallel"] = True
                            ddp_mode = False
                            QMessageBox.warning(
                                self,
                                "Multi-GPU: DataParallel",
                                "Distributed (DDP) training is not supported on Windows. Training will use DataParallel instead (slower but works)."
                            )
                        else:
                            cfg["use_dataparallel"] = False
                            ddp_mode = True
                    else:
                        cfg["use_dataparallel"] = False
                        ddp_mode = False
                    
                    with open(cfg_path, "w") as f:
                        json.dump(cfg, f, indent=2)
                else:
                    with open(cfg_path, "r") as f:
                        cfg = json.load(f)
                    cfg.update({
                        "resume": True,
                        "resume_checked": True,
                        "resume_path": resume_path,
                        "device": device_str,
                    })
                    
                    use_all_gpus = self.use_all_gpus_checkbox.isChecked()
                    num_gpus = torch.cuda.device_count()
                    os_is_windows = platform.system().lower().startswith("win")
                    if use_all_gpus and num_gpus > 1:
                        if os_is_windows:
                            cfg["use_dataparallel"] = True
                            ddp_mode = False
                            QMessageBox.warning(
                                self,
                                "Multi-GPU: DataParallel",
                                "Distributed (DDP) training is not supported on Windows. Training will use DataParallel instead (slower but works)."
                            )
                        else:
                            cfg["use_dataparallel"] = False
                            ddp_mode = True
                    else:
                        cfg["use_dataparallel"] = False
                        ddp_mode = False

                    with open(cfg_path, "w") as f:
                        json.dump(cfg, f, indent=2)

            else:
                # NEW RUN: Create a new folder, yaml, config etc.
                now = datetime.now()
                today_str = now.strftime("%d_%m_%Y")
                time_str = now.strftime("%H_%M_%S")
                model_file = os.path.basename(model_path)
                model_base, model_ext = os.path.splitext(model_file)
                model_base = model_base.replace(".", "_")
                model_type = "yaml" if model_ext == ".yaml" else "pt"
                run_id = f"{model_base}_{model_type}_{today_str}_{time_str}"
                run_folder = os.path.join(self.output_dir, run_id)
                os.makedirs(run_folder, exist_ok=True)
                logs_dir = os.path.join(run_folder, "logs")
                os.makedirs(logs_dir, exist_ok=True)
                log_path = os.path.join(logs_dir, f"train_{run_id}.log")

                # Prepare class names (auto pad for missing class ids)
                class_entries = self.classes_widget.get_classes()
                max_id = max(cls["id"] for cls in class_entries)
                names = ["placeholder"] * (max_id + 1)
                for cls in class_entries:
                    names[cls["id"]] = cls["name"]

                use_weights = self.use_weights_checkbox.isChecked()
                use_oversample = self.use_oversample_checkbox.isChecked()
                weights = [float(cls["weight"]) if use_weights else 1.0 for cls in class_entries]
                oversample = [float(cls["oversample"]) if use_oversample else 1.0 for cls in class_entries]

                yaml_path = os.path.join(run_folder, "config.yaml")
                with open(yaml_path, "w") as f:
                    yaml.safe_dump({
                        "path": self.dataset_path,
                        "train": self.train_path,
                        "val": self.val_path,
                        "names": names,
                        "nc": len(names)
                    }, f)

                cfg = base_settings.copy()
                cfg.update({
                    "model_path": model_path,
                    "yaml_path": yaml_path,
                    "run_id": run_id,
                    "log_path": log_path,
                    "crash_log_path": os.path.join(logs_dir, "crash.log"),
                    "device": device_str,
                    "model_name": model_base,
                    "classes": class_entries,
                    "resume": False,
                    "resume_checked": False,
                    "resume_path": "",
                })

                if not self.use_augmentation_checkbox.isChecked():
                    for key in [
                        "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
                        "mosaic", "mixup", "copy_paste", "cutmix", "fliplr", "flipud", "perspective", "bgr"
                    ]:
                        cfg[key] = 0.0

                # === AUTO-FALLBACK FOR WINDOWS DDP ===
                use_all_gpus = self.use_all_gpus_checkbox.isChecked()
                is_windows = sys.platform.startswith("win")
                multi_gpu = torch.cuda.device_count() > 1
                if use_all_gpus and is_windows and multi_gpu:
                    cfg["use_dataparallel"] = True
                    # Show a warning
                    QMessageBox.warning(
                        self,
                        "Fallback to DataParallel",
                        "Distributed (DDP) training is not supported on Windows. "
                        "Training will use DataParallel instead."
                    )
                else:
                    cfg["use_dataparallel"] = False

                cfg_path = os.path.join(run_folder, "train_config.json")
                with open(cfg_path, "w") as f:
                    json.dump(cfg, f, indent=2)

            # Set up environment
            env = os.environ.copy()
            env["YOLO_CACHE_DIR"] = os.path.join(run_folder, "cache")

            if ddp_mode:
                cmd = (
                    f'start cmd.exe /k "torchrun --nproc_per_node={num_gpus} \"{script}\" --train \"{cfg_path}\" '
                    '& echo. & echo Training finished. Press Q to close. & choice /c Q /n"'
                )
                env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(num_gpus))
            else:
                if device_str.startswith("cuda:"):
                    env["CUDA_VISIBLE_DEVICES"] = device_str.split(":")[1]
                else:
                    env["CUDA_VISIBLE_DEVICES"] = ""
                cmd = (
                    f'start cmd.exe /k "\"{sys.executable}\" -u \"{script}\" --train \"{cfg_path}\" '
                    '& echo. & echo Training finished. Press Q to close. & choice /c Q /n"'
                )

            logging.info("Launching subprocess: %s", cmd)
            try:
                p = subprocess.Popen(
                    cmd,
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                    env=env,
                    shell=True,
                )
                logging.info("Process started with PID %s", p.pid)
                self.training_processes.append(p)
                logging.info("Started training process: %s [device %s]", run_folder, device_str)
            except Exception as e:
                logging.error("Failed to launch process for model %s: %s", model_path, e)

            time.sleep(random.uniform(0.8, 1.5))

    def clean_cache(self):
        cache_dirs = []
        # Clean cache in all output_model directories
        if self.output_dir and os.path.isdir(self.output_dir):
            for d in os.listdir(self.output_dir):
                d_path = os.path.join(self.output_dir, d)
                cache_path = os.path.join(d_path, "cache")
                if os.path.isdir(cache_path):
                    cache_dirs.append(cache_path)
        # Clean global cache too, if any
        global_cache = os.path.join(os.path.expanduser("~"), ".cache", "ultralytics")
        if os.path.isdir(global_cache):
            cache_dirs.append(global_cache)

        cleaned = 0
        for c in cache_dirs:
            try:
                shutil.rmtree(c)
                logging.info(f"Deleted cache: {c}")
                cleaned += 1
            except Exception as e:
                logging.warning(f"Could not delete cache {c}: {e}")
        QMessageBox.information(self, "Cache Cleaner", f"Deleted {cleaned} cache folders.")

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
        import json
        from trainer.training_worker import training_worker

        config_index = sys.argv.index("--train") + 1
        config_path = sys.argv[config_index]
        with open(config_path, "r") as f:
            config = json.load(f)
            training_worker()
    else:
        import ctypes
        if sys.platform.startswith("win"):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("com.yourorg.yoloui")

        app = QApplication(sys.argv)

        icon_path = resource_path(r"icon.ico")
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
