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
    QStackedWidget, QHBoxLayout, QMessageBox, QCheckBox, QFrame, QSizePolicy
)
from PyQt6.QtGui import QIcon, QCloseEvent
from PyQt6.QtCore import Qt, QSettings

from widgets.ClassesWidget import ClassesWidget
from utils.process_utils import kill_process_tree, resource_path, safe_slot
from trainer.training_worker import training_worker
import shutil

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
        self.cache_checkbox.setDisabled(checked)

        # Grey out the label for prefetch as well
        if hasattr(self, 'prefetch_label'):
            self.prefetch_label.setEnabled(not checked)
        
        msg = "Disabled because In-Memory Dataset is enabled (forces workers=0)"
        if checked:
            self.workers_input.setToolTip(msg)
            self.pinmemory_checkbox.setToolTip(msg)
            self.persistent_checkbox.setToolTip(msg)
            self.prefetch_spinbox.setToolTip(msg)
            self.cache_checkbox.setToolTip(msg)
        else:
            self.workers_input.setToolTip("")
            self.pinmemory_checkbox.setToolTip("")
            self.persistent_checkbox.setToolTip("")
            self.prefetch_spinbox.setToolTip("")
            self.cache_checkbox.setToolTip("")

        if hasattr(self, "inmemory_info_frame"):
            self.inmemory_info_frame.setVisible(checked)

    def _init_page_zero(self):
        p = QWidget()
        l = QVBoxLayout()
        l.setSpacing(6)  # Reduce general vertical spacing
        l.setContentsMargins(12, 8, 12, 8)  # Tighter margins

        header = QLabel("Advanced Data Loading Options", alignment=Qt.AlignmentFlag.AlignCenter)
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
        self.prefetch_label = QLabel("Prefetch Factor:")
        pf_h.addWidget(self.prefetch_label)
        self.prefetch_spinbox = QSpinBox()
        self.prefetch_spinbox.setRange(1, 10)
        self.prefetch_spinbox.setValue(2)
        pf_h.addWidget(self.prefetch_spinbox)
        pf_h.setSpacing(4)
        l.addLayout(pf_h)

        self.inmemory_checkbox = QCheckBox("Use In‑Memory Dataset")
        self.inmemory_checkbox.toggled.connect(self._handle_inmemory_toggle)
        l.addWidget(self.inmemory_checkbox)

        # Info label with tight padding/margin
        common_style = (
            "color: gray; font-size: 9pt; font-style: italic;"
            "margin-top:0px;margin-bottom:0px;margin-left:0px;margin-right:0px;"
            "padding-top:2px;padding-bottom:2px;padding-left:8px;padding-right:8px;"
        )
        self.inmemory_combined_label = QLabel(
            "Disables worker-related options to prevent crashes.<br>"
            "<span style='color:#888;'>Note: Ultralytics YOLO will still load images from disk.</span><br>"
            "<b>'In-Memory Dataset'</b> only sets workers=0 to avoid crashes.<br>"
            "<span style='color:#c77d00;'>Full in-memory loading is available with custom training scripts.</span>"
        )
        self.inmemory_combined_label.setStyleSheet(common_style)
        self.inmemory_combined_label.setWordWrap(True)
        self.inmemory_combined_label.setTextFormat(Qt.TextFormat.RichText)

        self.inmemory_info_frame = QFrame()
        info_layout = QVBoxLayout()
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(0)
        info_layout.addWidget(self.inmemory_combined_label)
        self.inmemory_info_frame.setLayout(info_layout)
        self.inmemory_info_frame.setVisible(self.inmemory_checkbox.isChecked())
        self.inmemory_info_frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        l.addWidget(self.inmemory_info_frame)

        # Add a little extra spacing before the next checkbox
        l.addSpacing(2)

        self.augment_checkbox = QCheckBox("Enable Light Augmentation (RAM Only)")
        self.augment_checkbox.setChecked(False)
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
        self.patience_input = self.create_spinbox("Patience (epochs, F1):", 1, 100, 5, l)  # default 5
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

        b_clean = QPushButton("Clean All Cache")
        b_clean.clicked.connect(self._log_action(self.clean_cache, "Clean All Cache"))
        l.addWidget(b_clean)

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
            "patience": self.patience_input,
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
            "patience": self.patience_input.value(),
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
            self.patience_input.setValue(s.get("patience", 5))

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

            # Get padded names list with placeholder for missing class IDs
            class_entries = self.classes_widget.get_classes()
            max_id = max(cls["id"] for cls in class_entries)
            names = ["placeholder"] * (max_id + 1)
            for cls in class_entries:
                names[cls["id"]] = cls["name"]

            yaml_path = os.path.join(out_dir, "config.yaml")
            class_entries = self.classes_widget.get_classes()
            max_id = max(cls["id"] for cls in class_entries)
            names = ["placeholder"] * (max_id + 1)
            for cls in class_entries:
                names[cls["id"]] = cls["name"]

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
                logging.info("Started training process: %s [device %s]", run_id, device_str)
            except Exception as e:
                logging.error("Failed to launch process for model %s: %s", model_path, e)

            time.sleep(random.uniform(0.8, 1.5))  # Stagger process launch

        logging.info("All training jobs launched.")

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
        from trainer.training_worker import training_worker, inmemory_training_worker

        config_index = sys.argv.index("--train") + 1
        config_path = sys.argv[config_index]
        with open(config_path, "r") as f:
            config = json.load(f)
        if config.get("in_memory", False):
            inmemory_training_worker(config_path)
        else:
            training_worker()
    else:
        import ctypes
        if sys.platform.startswith("win"):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("com.yourorg.yoloui")

        # 1) Construct the QApplication first
        app = QApplication(sys.argv)

        # 2) Then load your icon (now safe to create QPixmap)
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
