import sys
import os
import json
import yaml
import torch
import subprocess
import shlex
from PyQt6.QtCore import Qt, QTimer, QThread
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QStackedWidget, QListWidget,
    QHBoxLayout, QTextEdit, QMessageBox
)

def training_worker():
    # Training Worker Mode:
    # This block only runs if the script is executed with the '--train' flag.
    if len(sys.argv) < 3:
        print("Usage: <executable> --train <config_json>")
        sys.exit(1)
    config_file = sys.argv[2]
    try:
        with open(config_file, "r") as f:
            config = json.load(f)
        model_path = config.get("model_path")
        yaml_path = config.get("yaml_path")
        epochs = config.get("epochs")
        imgsz = config.get("imgsz")
        device = config.get("device")
        lr0 = config.get("lr0")
        batch = config.get("batch")
        workers = config.get("workers")
        patience = config.get("patience")
        # Print a starting message (this output goes to the CMD)
        print(f"Starting training for model: {model_path}")
        # Import ultralytics only when needed for training
        from ultralytics import YOLO
        model = YOLO(model_path)
        model.train(data=yaml_path, epochs=epochs, imgsz=imgsz, device=device,
                    lr0=lr0, batch=batch, workers=workers, patience=patience)
        print("Training finished successfully.")
    except Exception as e:
        print(f"Error during training: {e}")
        sys.exit(1)
    sys.exit(0)

# --------------------- GUI Application ---------------------
class LogUpdater(QThread):
    def __init__(self, output_dir, model_paths, parent=None):
        super().__init__(parent)
        self.output_dir = output_dir
        self.model_paths = model_paths

    def run(self):
        all_logs = ""
        for i, model_path in enumerate(self.model_paths):
            model_output_dir = os.path.join(self.output_dir, f"output_model_{i+1}")
            log_file = os.path.join(model_output_dir, "log.txt")
            if os.path.exists(log_file):
                with open(log_file, "r") as f:
                    all_logs += f"\nModel {i+1} Logs:\n{f.read()}\n"
        return all_logs

class YOLOTrainer(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLO Training UI")
        self.setGeometry(100, 100, 600, 600)

        self.stack = QStackedWidget()
        self.layout = QVBoxLayout()
        self.layout.addWidget(self.stack)
        self.setLayout(self.layout)

        self.model_paths = []  # List for storing multiple models
        self.dataset_path = None
        self.train_path = None
        self.val_path = None
        self.class_names = {}
        self.logs = None
        self.output_dir = None  # Directory to store all outputs

        self.init_page_one()
        self.init_page_two()
        self.init_page_three()

        # Load the last used output directory and settings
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

        # Add parameters in the specified order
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

        # Timer for live log updates
        self.log_timer = QTimer()
        self.log_timer.timeout.connect(self.update_logs)
        self.log_timer.start(1000)  # Update every second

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
            self.save_last_output_dir()  # Save the last used output directory
            self.load_settings()  # Load settings from the selected output directory

    def add_class(self):
        class_name = self.class_input.text().strip()
        if class_name:
            if class_name in self.class_names.values():
                QMessageBox.warning(self, "Duplicate Class", "Class name already exists.")
                return
            class_index = max(self.class_names.keys(), default=-1) + 1
            self.class_names[class_index] = class_name
            self.class_list.addItem(f"{class_index}: {class_name}")
            self.class_input.clear()

    def remove_class(self):
        selected_item = self.class_list.currentItem()
        if selected_item:
            class_index = int(selected_item.text().split(":")[0])
            del self.class_names[class_index]
            self.class_names = {i: name for i, name in enumerate(self.class_names.values())}  # Re-indexing
            self.class_list.clear()
            for index, class_name in self.class_names.items():
                self.class_list.addItem(f"{index}: {class_name}")

    def validate_paths(self):
        paths = [self.dataset_path, self.train_path, self.val_path, self.output_dir]
        for path in paths:
            if not os.path.exists(path):
                return False
        return True

    def start_training(self):
        # Validate that all paths and classes are selected
        if not all([self.model_paths, self.dataset_path, self.train_path, self.val_path, self.output_dir]):
            QMessageBox.critical(self, "Error", "Please select all paths before training.")
            return
        if not self.class_names:
            QMessageBox.critical(self, "Error", "No classes defined.")
            return
        if not self.validate_paths():
            QMessageBox.critical(self, "Error", "One or more paths are invalid.")
            return

        self.save_settings()  # Save settings before starting training
        self.logs.append("Starting Training...")

        # Determine device settings
        selected_device = self.device_select.currentText()
        if selected_device == "cuda" and torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
        else:
            num_gpus = 0  # CPU mode

        # Global training parameters
        epochs = self.epochs_input.value()
        imgsz = int(self.imgsz_input.currentText())
        lr0 = self.lr_input.value()
        total_batch = self.batch_input.value()
        total_workers = self.workers_input.value()
        patience = self.patience_input.value()

        # Always use the current Python interpreter (sys.executable) to avoid file association issues
        exe_path = sys.executable
        # Also get the absolute path to the current script file
        script_path = os.path.abspath(__file__)

        import math  # For resource division calculations

        # Launch training for each model
        for i, model_path in enumerate(self.model_paths):
            model_output_dir = os.path.join(self.output_dir, f"output_model_{i+1}")
            os.makedirs(model_output_dir, exist_ok=True)

            # Generate a unique YAML config for each model
            config_data = {
                "path": self.dataset_path,
                "train": self.train_path,
                "val": self.val_path,
                "names": self.class_names,
            }
            yaml_path = os.path.join(model_output_dir, "config.yaml")
            with open(yaml_path, "w") as f:
                yaml.safe_dump(config_data, f, default_flow_style=False)

            # Assign device and adjust resources for CUDA (if available)
            if selected_device == "cuda" and num_gpus > 0:
                assigned_device = f"cuda:{i % num_gpus}"
                # Calculate approximate jobs per GPU for resource division
                jobs_per_gpu = math.ceil(len(self.model_paths) / num_gpus)
                effective_batch = max(1, total_batch // jobs_per_gpu)
                effective_workers = max(1, total_workers // jobs_per_gpu)
            else:
                assigned_device = "cpu"
                effective_batch = total_batch
                effective_workers = total_workers

            # Prepare training configuration for worker mode
            train_config = {
                "model_path": model_path,
                "yaml_path": yaml_path,
                "epochs": epochs,
                "imgsz": imgsz,
                "device": assigned_device,
                "lr0": lr0,
                "batch": effective_batch,
                "workers": effective_workers,
                "patience": patience
            }
            json_config_path = os.path.join(model_output_dir, "train_config.json")
            with open(json_config_path, "w") as f:
                json.dump(train_config, f)

            # Build the command to launch the training worker mode.
            # We use sys.executable and the current script path to force the Python interpreter.
            # This avoids any file association that might redirect to VS Code.
            command = f'"{exe_path}" "{script_path}" --train "{json_config_path}"'
            if os.name == "nt":
                # For Windows, open one CMD window per model using /C to run the command and close
                subprocess.Popen(f'start "" cmd.exe /C "{command}"', shell=True)
            else:
                # For Linux/macOS, use a terminal emulator (with fallback)
                exe_path_quoted = shlex.quote(exe_path)
                script_path_quoted = shlex.quote(script_path)
                json_config_quoted = shlex.quote(json_config_path)
                command = f'{exe_path_quoted} {script_path_quoted} --train {json_config_quoted}'
                preferred_terminal = "gnome-terminal"
                fallback_terminal = "xterm"
                try:
                    subprocess.Popen(f'{preferred_terminal} -- bash -c \'{command}; exec bash\'', shell=True)
                except FileNotFoundError:
                    try:
                        subprocess.Popen(f'{fallback_terminal} -e "{command}"', shell=True)
                    except FileNotFoundError:
                        self.logs.append(f"Error: Unable to launch terminal. Tried {preferred_terminal} and {fallback_terminal}.")

        self.logs.append("All training processes started in separate terminals!")

    def update_logs(self):
        """Update the logs to show only the latest entries from each model's log file."""
        if not self.output_dir:
            return

        max_lines = 100
        combined_logs = []
        
        # Process each model's log file
        for i in range(len(self.model_paths)):
            model_output_dir = os.path.join(self.output_dir, f"output_model_{i+1}")
            log_file = os.path.join(model_output_dir, "log.txt")
            # Add a clear header for each model's logs
            combined_logs.append(f"===== Model {i+1} Logs =====\n")
            if os.path.exists(log_file):
                with open(log_file, "r") as f:
                    lines = f.readlines()
                    # Use only the last max_lines lines
                    last_lines = lines[-max_lines:] if len(lines) > max_lines else lines
                    combined_logs.extend(last_lines)
            else:
                combined_logs.append("Log file not found.\n")
            combined_logs.append("\n")  # Blank line for separation

        # Update the text edit with the new log content
        self.logs.setPlainText("".join(combined_logs))
        # Scroll to the bottom to show the most recent logs
        scrollbar = self.logs.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def closeEvent(self, event):
        """Override the close event to clear the logs before closing the GUI."""
        self.logs.clear()  # Clear the logs
        event.accept()  # Accept the close event

    def save_logs(self):
        if self.logs.toPlainText():
            save_path, _ = QFileDialog.getSaveFileName(self, "Save Logs", "", "Text Files (*.txt)")
            if save_path:
                with open(save_path, "w") as f:
                    f.write(self.logs.toPlainText())

    def save_settings(self):
        if not self.output_dir:
            self.logs.append("Error: Output directory not selected. Cannot save settings.")
            return

        # Ensure the output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

        # Save all settings in the output directory
        settings_path = os.path.join(self.output_dir, "settings.json")
        settings = {
            "model_paths": self.model_paths,  # Save absolute paths of selected models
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
            "classes": list(self.class_names.values()),  # Save as a list
        }
        with open(settings_path, "w") as f:
            json.dump(settings, f)
        self.logs.append(f"Settings saved to {settings_path}")

    def load_settings(self):
        """Load settings in a non-blocking way."""
        if not self.output_dir:
            self.logs.append("Error: Output directory not selected. Cannot load settings.")
            return

        settings_path = os.path.join(self.output_dir, "settings.json")
        if os.path.exists(settings_path):
            # Use QTimer to load settings asynchronously
            QTimer.singleShot(0, lambda: self._load_settings_async(settings_path))
        else:
            self.logs.append("No settings file found in the output directory.")

    def _load_settings_async(self, settings_path):
        """Load settings asynchronously."""
        with open(settings_path, "r") as f:
            settings = json.load(f)
            self.model_paths = settings.get("model_paths", [])  # Load absolute paths of selected models
            self.dataset_path = settings.get("dataset_path", "")
            self.train_path = settings.get("train_path", "")
            self.val_path = settings.get("val_path", "")
            self.output_dir = settings.get("output_dir", "")
            self.epochs_input.setValue(settings.get("epochs", 20))
            self.imgsz_input.setCurrentText(str(settings.get("imgsz", 640)))  # Load as string
            self.device_select.setCurrentText(settings.get("device", "cuda"))
            self.lr_input.setValue(settings.get("lr", 0.001))
            self.batch_input.setValue(settings.get("batch", 8))
            self.workers_input.setValue(settings.get("workers", 1))  # Added workers
            self.patience_input.setValue(settings.get("patience", 10))  # Added patience

            # Load classes from the list
            self.class_names = {i: name for i, name in enumerate(settings.get("classes", []))}

            # Update the class list in the UI
            self.class_list.clear()
            for index, class_name in self.class_names.items():
                self.class_list.addItem(f"{index}: {class_name}")

            # Update the UI with loaded paths
            self.dataset_label.setText(f"Selected Dataset: {self.dataset_path}")
            self.train_label.setText(f"Selected Train: {self.train_path}")
            self.val_label.setText(f"Selected Validation: {self.val_path}")
            self.model_label.setText(f"Selected Models: {', '.join([os.path.basename(p) for p in self.model_paths])}")

        self.logs.append(f"Settings loaded from {settings_path}")

    def save_last_output_dir(self):
        """Save the last used output directory to a file in the user's home directory."""
        if self.output_dir:
            home_dir = os.path.expanduser("~")  # Get the user's home directory
            last_output_dir_file = os.path.join(home_dir, "last_output_dir.txt")
            if os.path.exists(self.output_dir) and os.access(self.output_dir, os.W_OK):
                with open(last_output_dir_file, "w") as f:
                    f.write(self.output_dir)
            else:
                self.logs.append("Last output directory is invalid or inaccessible.")

    def load_last_output_dir(self):
        """Load the last used output directory from a file in the user's home directory."""
        home_dir = os.path.expanduser("~")  # Get the user's home directory
        last_output_dir_file = os.path.join(home_dir, "last_output_dir.txt")
        if os.path.exists(last_output_dir_file):
            with open(last_output_dir_file, "r") as f:
                self.output_dir = f.read().strip()
                if os.path.exists(self.output_dir):  # Check if the directory still exists
                    self.output_label.setText(f"Selected Output Directory: {self.output_dir}")
                    return True
                else:
                    self.logs.append("Last used output directory no longer exists.")
        return False

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    # Decide whether to run training worker mode or the GUI
    if len(sys.argv) > 1 and sys.argv[1] == "--train":
        training_worker()
    else:
        app = QApplication(sys.argv)
        window = YOLOTrainer()
        window.show()
        sys.exit(app.exec())
