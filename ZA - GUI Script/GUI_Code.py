import sys
import os
import yaml
import torch
import json
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon, QPixmap, QFont, QColor, QPalette, QBrush
from PyQt6.QtCore import QSize, QRect, QPoint, Qt as QtCore
from PyQt6.QtGui import QPalette, QColor, QBrush, QFont, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QStackedWidget, QListWidget, QHBoxLayout, QTextEdit
)
from ultralytics import YOLO


class YOLOTrainer(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLO Training UI")
        self.setGeometry(100, 100, 600, 600)

        self.stack = QStackedWidget()
        self.layout = QVBoxLayout()
        self.layout.addWidget(self.stack)
        self.setLayout(self.layout)

        self.model_path = None
        self.dataset_path = None
        self.train_path = None
        self.val_path = None
        self.class_names = {}
        self.logs = None
        self.settings_file = "settings.json"

        self.init_page_one()
        self.init_page_two()
        self.init_page_three()

        # Load previous settings
        self.load_settings()

        self.stack.setCurrentIndex(0)

    def init_page_one(self):
        page = QWidget()
        layout = QVBoxLayout()

        self.model_label = QLabel("Select YOLO Model (.pt): Not selected")
        self.model_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.model_label)

        self.model_button = QPushButton("Browse Model")
        self.model_button.clicked.connect(self.select_model)
        layout.addWidget(self.model_button)

        self.epochs_input = self.create_spinbox("Epochs:", 1, 999, 20, layout)
        self.imgsz_input = self.create_combobox("Image Size:", ["320", "416", "512", "640", "1280"], 3, layout)
        self.device_select = self.create_combobox("Select Device:", ["cuda", "cpu"], 0, layout)
        self.lr_input = self.create_doublespinbox("Learning Rate:", 0.000001, 1.0, 0.001, layout)
        self.batch_input = self.create_spinbox("Batch Size:", 1, 999, 8, layout)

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

        self.class_count_input = self.create_spinbox("Number of Classes:", 1, 999, 1, layout)
        self.class_list = QListWidget()
        layout.addWidget(self.class_list)

        self.class_input = QLineEdit()
        layout.addWidget(QLabel("Enter Class Name:"))
        layout.addWidget(self.class_input)

        self.add_class_button = QPushButton("Add Class")
        self.add_class_button.clicked.connect(self.add_class)
        layout.addWidget(self.add_class_button)

        self.train_button = QPushButton("Start Training")
        self.train_button.clicked.connect(self.start_training)
        layout.addWidget(self.train_button)

        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self.stack.setCurrentIndex(1))  # Go back to Page 2
        layout.addWidget(self.previous_button)

        logs_label = QLabel("Training Logs:")
        logs_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(logs_label)

        self.logs = QTextEdit()
        self.logs.setReadOnly(True)
        layout.addWidget(self.logs)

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

    def select_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select YOLO Model", "", "YOLO Model (*.pt)")
        if file_path:
            self.model_path = file_path
            self.model_label.setText(f"Selected Model: {os.path.basename(file_path)}")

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

    def add_class(self):
        class_name = self.class_input.text().strip()
        if class_name:
            class_index = len(self.class_names)
            self.class_names[class_index] = class_name
            self.class_list.addItem(f"{class_index}: {class_name}")
            self.class_input.clear()

    def start_training(self):
        if not all([self.model_path, self.dataset_path, self.train_path, self.val_path]):
            print("Error: Please select all paths before training.")
            return

        # Show logs
        self.logs.append("Starting Training...")

        config_data = {
            "path": self.dataset_path,
            "train": self.train_path,
            "val": self.val_path,
            "names": self.class_names,
        }

        yaml_path = os.path.join(self.dataset_path, "config.yaml")
        with open(yaml_path, "w") as f:
            yaml.dump(config_data, f, default_flow_style=False)

        # Check for available GPU
        device = self.device_select.currentText()
        if device == "cuda" and torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        self.logs.append(f"Using device: {device}")

        # Load the model
        model = YOLO(self.model_path)
        model.train(
            data=yaml_path,
            epochs=self.epochs_input.value(),
            imgsz=int(self.imgsz_input.currentText()),
            device=device,
            lr0=self.lr_input.value(),
            batch=self.batch_input.value(),
        )

        self.logs.append("Training complete!")
        self.save_settings()

    def save_settings(self):
        settings = {
            "model_path": self.model_path,
            "dataset_path": self.dataset_path,
            "epochs": self.epochs_input.value(),
            "imgsz": self.imgsz_input.currentText(),
            "device": self.device_select.currentText(),
        }
        with open(self.settings_file, "w") as f:
            json.dump(settings, f)

    def load_settings(self):
        if os.path.exists(self.settings_file):
            with open(self.settings_file, "r") as f:
                settings = json.load(f)
                self.model_path = settings.get("model_path", "")
                self.dataset_path = settings.get("dataset_path", "")
                self.epochs_input.setValue(settings.get("epochs", 20))
                self.imgsz_input.setCurrentText(settings.get("imgsz", "640"))
                self.device_select.setCurrentText(settings.get("device", "cuda"))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YOLOTrainer()
    window.show()
    sys.exit(app.exec())
