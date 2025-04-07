import os
import sys
import json
import yaml
import torch
import subprocess
import shlex
import logging
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QStackedWidget, QListWidget,
    QHBoxLayout, QTextEdit, QMessageBox
)

# -------- LOGGING SETUP --------
base_path = os.path.dirname(sys.executable if getattr(sys, 'frozen', False) else __file__)
log_dir = os.path.join(base_path, "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "app_log.txt")

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logging.info("Application started.")
# --------------------------------

def training_worker():
    # Restore stdout/stderr so Ultralytics prints show in CMD too
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    
    if len(sys.argv) < 3:
        logging.error("Usage: <executable> --train <config_json>")
        sys.exit(1)
    config_file = sys.argv[2]
    try:
        with open(config_file, "r") as f:
            config = json.load(f)

        logging.info("Training config loaded successfully.")
        logging.info(json.dumps(config, indent=2))

        from ultralytics import YOLO
        model = YOLO(config.get("model_path"))
        model.train(
            data=config.get("yaml_path"),
            epochs=config.get("epochs"),
            imgsz=config.get("imgsz"),
            device=config.get("device"),
            lr0=config.get("lr0"),
            batch=config.get("batch"),
            workers=config.get("workers"),
            patience=config.get("patience")
        )
        logging.info("Training finished successfully.")
    except Exception as e:
        logging.error(f"Error during training: {e}")
        sys.exit(1)
    sys.exit(0)

class YOLOTrainer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Training UI")
        self.setGeometry(100, 100, 600, 600)

        self.stack = QStackedWidget()
        self.layout = QVBoxLayout()
        self.layout.addWidget(self.stack)
        self.setLayout(self.layout)

        self.model_paths = []
        self.dataset_path = None
        self.train_path = None
        self.val_path = None
        self.class_names = {}
        self.logs = None
        self.output_dir = None

        self.init_page_one()
        self.init_page_two()
        self.init_page_three()

        if self.load_last_output_dir():
            self.load_settings()
        self.stack.setCurrentIndex(0)

    def init_page_one(self):
        page = QWidget()
        layout = QVBoxLayout()

        self.model_label = QLabel("Select YOLO Models (.pt): Not selected")
        self.model_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.model_label)

        self.model_button = QPushButton("Browse Models")
        self.model_button.clicked.connect(self.select_models)
        layout.addWidget(self.model_button)

        self.epochs_input = self.create_spinbox("Epochs:", 1, 999, 20, layout)
        self.imgsz_input = self.create_combobox("Image Size:", ["320", "416", "512", "640", "1280"], 3, layout)
        self.device_select = self.create_combobox("Select Device:", ["cuda", "cpu"], 0, layout)
        self.lr_input = self.create_doublespinbox("Learning Rate:", 0.000001, 1.0, 0.001, layout)
        self.batch_input = self.create_spinbox("Batch Size:", 1, 999, 8, layout)
        self.workers_input = self.create_spinbox("Workers:", 1, 999, 1, layout)
        self.patience_input = self.create_spinbox("Patience:", 1, 999, 10, layout)

        self.output_label = QLabel("Select Output Directory: Not selected")
        self.output_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.output_label)

        self.output_button = QPushButton("Browse Output Directory")
        self.output_button.clicked.connect(self.select_output_dir)
        layout.addWidget(self.output_button)

        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        layout.addWidget(self.next_button)

        page.setLayout(layout)
        self.stack.addWidget(page)

    def init_page_two(self):
        page = QWidget()
        layout = QVBoxLayout()

        self.dataset_label = QLabel("Select Dataset Path: Not selected")
        self.dataset_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.dataset_label)

        self.dataset_button = QPushButton("Browse Dataset")
        self.dataset_button.clicked.connect(self.select_dataset)
        layout.addWidget(self.dataset_button)

        self.train_label = QLabel("Select Train Images Path: Not selected")
        self.train_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.train_label)

        self.train_button = QPushButton("Browse Train")
        self.train_button.clicked.connect(self.select_train)
        layout.addWidget(self.train_button)

        self.val_label = QLabel("Select Validation Images Path: Not selected")
        self.val_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.val_label)

        self.val_button = QPushButton("Browse Validation")
        self.val_button.clicked.connect(self.select_val)
        layout.addWidget(self.val_button)

        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(lambda: self.stack.setCurrentIndex(2))
        layout.addWidget(self.next_button)

        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        layout.addWidget(self.previous_button)

        page.setLayout(layout)
        self.stack.addWidget(page)

    def init_page_three(self):
        page = QWidget()
        layout = QVBoxLayout()

        self.class_list = QListWidget()
        layout.addWidget(self.class_list)

        self.class_input = QLineEdit()
        layout.addWidget(QLabel("Enter Class Name:"))
        layout.addWidget(self.class_input)

        self.add_class_button = QPushButton("Add Class")
        self.add_class_button.clicked.connect(self.add_class)
        layout.addWidget(self.add_class_button)

        self.remove_class_button = QPushButton("Remove Selected Class")
        self.remove_class_button.clicked.connect(self.remove_class)
        layout.addWidget(self.remove_class_button)

        self.train_button = QPushButton("Start Training")
        self.train_button.clicked.connect(self.start_training)
        layout.addWidget(self.train_button)

        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        layout.addWidget(self.previous_button)

        logs_label = QLabel("Training Logs:")
        logs_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(logs_label)

        self.logs = QTextEdit()
        self.logs.setReadOnly(True)
        layout.addWidget(self.logs)

        self.clear_logs_button = QPushButton("Clear Logs")
        self.clear_logs_button.clicked.connect(lambda: self.logs.clear())
        layout.addWidget(self.clear_logs_button)

        self.save_logs_button = QPushButton("Save Logs")
        self.save_logs_button.clicked.connect(self.save_logs)
        layout.addWidget(self.save_logs_button)

        self.log_timer = QTimer()
        self.log_timer.timeout.connect(self.update_logs)
        self.log_timer.start(1000)

        page.setLayout(layout)
        self.stack.addWidget(page)

    def create_spinbox(self, label, min_val, max_val, default, layout):
        hbox = QHBoxLayout()
        lbl = QLabel(label)
        input_box = QSpinBox()
        input_box.setRange(min_val, max_val)
        input_box.setValue(default)
        hbox.addWidget(lbl)
        hbox.addWidget(input_box)
        layout.addLayout(hbox)
        return input_box

    def create_combobox(self, label, options, default_index, layout):
        hbox = QHBoxLayout()
        lbl = QLabel(label)
        combo = QComboBox()
        combo.addItems(options)
        combo.setCurrentIndex(default_index)
        hbox.addWidget(lbl)
        hbox.addWidget(combo)
        layout.addLayout(hbox)
        return combo

    def create_doublespinbox(self, label, min_val, max_val, default, layout):
        hbox = QHBoxLayout()
        lbl = QLabel(label)
        input_box = QDoubleSpinBox()
        input_box.setDecimals(6)
        input_box.setRange(min_val, max_val)
        input_box.setValue(default)
        hbox.addWidget(lbl)
        hbox.addWidget(input_box)
        layout.addLayout(hbox)
        return input_box

    def select_models(self):
        file_paths, _ = QFileDialog.getOpenFileNames(self, "Select YOLO Models", "", "YOLO Model (*.pt)")
        if file_paths:
            self.model_paths = file_paths
            self.model_label.setText(f"Selected Models: {', '.join([os.path.basename(p) for p in self.model_paths])}")

    def select_dataset(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if folder_path:
            self.dataset_path = folder_path
            self.dataset_label.setText(f"Selected Dataset: {folder_path}")

    def select_train(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Train Images Folder")
        if folder_path:
            self.train_path = folder_path
            self.train_label.setText(f"Selected Train: {folder_path}")

    def select_val(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Validation Images Folder")
        if folder_path:
            self.val_path = folder_path
            self.val_label.setText(f"Selected Validation: {folder_path}")

    def select_output_dir(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if folder_path:
            self.output_dir = folder_path
            self.output_label.setText(f"Selected Output Directory: {folder_path}")
            self.save_last_output_dir()
            self.load_settings()

    def add_class(self):
        class_name = self.class_input.text().strip()
        if class_name and class_name not in self.class_names.values():
            class_index = max(self.class_names.keys(), default=-1) + 1
            self.class_names[class_index] = class_name
            self.class_list.addItem(f"{class_index}: {class_name}")
            self.class_input.clear()

    def remove_class(self):
        selected_item = self.class_list.currentItem()
        if selected_item:
            class_index = int(selected_item.text().split(":")[0])
            del self.class_names[class_index]
            self.class_names = {i: name for i, name in enumerate(self.class_names.values())}
            self.class_list.clear()
            for index, class_name in self.class_names.items():
                self.class_list.addItem(f"{index}: {class_name}")

    def validate_paths(self):
        return all(os.path.exists(p) for p in [self.dataset_path, self.train_path, self.val_path, self.output_dir])

    def start_training(self):
        if not all([self.model_paths, self.dataset_path, self.train_path, self.val_path, self.output_dir]):
            QMessageBox.critical(self, "Error", "Please select all paths before training.")
            return
        if not self.class_names:
            QMessageBox.critical(self, "Error", "No classes defined.")
            return
        if not self.validate_paths():
            QMessageBox.critical(self, "Error", "One or more paths are invalid.")
            return

        self.save_settings()
        self.logs.append("Starting Training...")

        selected_device = self.device_select.currentText()
        num_gpus = torch.cuda.device_count() if selected_device == "cuda" and torch.cuda.is_available() else 0

        import math
        exe_path = sys.executable  # Only use this. Do NOT add script path when frozen.

        for i, model_path in enumerate(self.model_paths):
            model_output_dir = os.path.join(self.output_dir, f"output_model_{i+1}")
            os.makedirs(model_output_dir, exist_ok=True)

            # Write YAML file
            yaml_path = os.path.join(model_output_dir, "config.yaml")
            with open(yaml_path, "w") as f:
                yaml.safe_dump({
                    "path": self.dataset_path,
                    "train": self.train_path,
                    "val": self.val_path,
                    "names": self.class_names,
                }, f)

            assigned_device = f"cuda:{i % num_gpus}" if num_gpus > 0 else "cpu"
            jobs_per_gpu = math.ceil(len(self.model_paths) / num_gpus) if num_gpus > 0 else 1
            effective_batch = max(1, self.batch_input.value() // jobs_per_gpu)
            effective_workers = max(1, self.workers_input.value() // jobs_per_gpu)

            config = {
                "model_path": model_path,
                "yaml_path": yaml_path,
                "epochs": self.epochs_input.value(),
                "imgsz": int(self.imgsz_input.currentText()),
                "device": assigned_device,
                "lr0": self.lr_input.value(),
                "batch": effective_batch,
                "workers": effective_workers,
                "patience": self.patience_input.value()
            }

            config_path = os.path.join(model_output_dir, "train_config.json")
            with open(config_path, "w") as f:
                json.dump(config, f)

            # Per-model log path
            log_path = os.path.join(model_output_dir, "log.txt")

            # Corrected command using only exe_path
            command = f'"{exe_path}" --train "{config_path}" > "{log_path}" 2>&1'
            command = f'echo Launching training... & {command} & echo Training ended. & pause'

            subprocess.Popen(f'start "" cmd.exe /K "{command}"', shell=True)

        self.logs.append("All training processes started in separate CMD windows!")

    def update_logs(self):
        if not self.output_dir:
            return
        max_lines = 100
        combined_logs = []
        for i in range(len(self.model_paths)):
            log_file = os.path.join(self.output_dir, f"output_model_{i+1}", "log.txt")
            combined_logs.append(f"===== Model {i+1} Logs =====\n")
            if os.path.exists(log_file):
                with open(log_file, "r") as f:
                    lines = f.readlines()[-max_lines:]
                    combined_logs.extend(lines)
            else:
                combined_logs.append("Log file not found.\n")
            combined_logs.append("\n")
        self.logs.setPlainText("".join(combined_logs))
        self.logs.verticalScrollBar().setValue(self.logs.verticalScrollBar().maximum())

    def closeEvent(self, event):
        self.logs.clear()
        event.accept()

    def save_logs(self):
        if self.logs.toPlainText():
            save_path, _ = QFileDialog.getSaveFileName(self, "Save Logs", "", "Text Files (*.txt)")
            if save_path:
                with open(save_path, "w") as f:
                    f.write(self.logs.toPlainText())

    def save_last_output_dir(self):
        if self.output_dir:
            home_dir = os.path.expanduser("~")
            path = os.path.join(home_dir, "last_output_dir.txt")
            with open(path, "w") as f:
                f.write(self.output_dir)

    def load_last_output_dir(self):
        home_dir = os.path.expanduser("~")
        path = os.path.join(home_dir, "last_output_dir.txt")
        if os.path.exists(path):
            with open(path, "r") as f:
                self.output_dir = f.read().strip()
                if os.path.exists(self.output_dir):
                    self.output_label.setText(f"Selected Output Directory: {self.output_dir}")
                    return True
        return False

    def save_settings(self):
        if not self.output_dir:
            self.logs.append("Error: Output directory not selected. Cannot save settings.")
            return

        os.makedirs(self.output_dir, exist_ok=True)
        settings_path = os.path.join(self.output_dir, "settings.json")

        settings = {
            "model_paths": self.model_paths,
            "dataset_path": self.dataset_path,
            "train_path": self.train_path,
            "val_path": self.val_path,
            "output_dir": self.output_dir,
            "epochs": self.epochs_input.value(),
            "imgsz": int(self.imgsz_input.currentText()),
            "device": self.device_select.currentText(),
            "lr": self.lr_input.value(),
            "batch": self.batch_input.value(),
            "workers": self.workers_input.value(),
            "patience": self.patience_input.value(),
            "classes": list(self.class_names.values()),
        }

        with open(settings_path, "w") as f:
            json.dump(settings, f)

        self.logs.append(f"Settings saved to {settings_path}")

    def load_settings(self):
        if not self.output_dir:
            return
        path = os.path.join(self.output_dir, "settings.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                s = json.load(f)
            self.model_paths = s.get("model_paths", [])
            self.dataset_path = s.get("dataset_path", "")
            self.train_path = s.get("train_path", "")
            self.val_path = s.get("val_path", "")
            self.epochs_input.setValue(s.get("epochs", 20))
            self.imgsz_input.setCurrentText(str(s.get("imgsz", 640)))
            self.device_select.setCurrentText(s.get("device", "cuda"))
            self.lr_input.setValue(s.get("lr", 0.001))
            self.batch_input.setValue(s.get("batch", 8))
            self.workers_input.setValue(s.get("workers", 1))
            self.patience_input.setValue(s.get("patience", 10))
            self.class_names = {i: name for i, name in enumerate(s.get("classes", []))}
            self.class_list.clear()
            for i, name in self.class_names.items():
                self.class_list.addItem(f"{i}: {name}")
            self.dataset_label.setText(f"Selected Dataset: {self.dataset_path}")
            self.train_label.setText(f"Selected Train: {self.train_path}")
            self.val_label.setText(f"Selected Validation: {self.val_path}")
            self.model_label.setText(f"Selected Models: {', '.join([os.path.basename(p) for p in self.model_paths])}")
            self.logs.append(f"Settings loaded from {path}")


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()

    # Log all command-line arguments for debugging
    logging.debug(f"Command-line arguments: {sys.argv}")

    # Robust: check if '--train' flag is passed (any position)
    if any(arg == "--train" for arg in sys.argv):
        training_worker()
    else:
        app = QApplication(sys.argv)
        window = YOLOTrainer()
        window.show()
        sys.exit(app.exec())
