import sys
import os
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog, QLineEdit, QSpinBox, QDoubleSpinBox
)
from ultralytics import YOLO

class YOLOTrainer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Training UI")
        self.setGeometry(100, 100, 500, 300)

        layout = QVBoxLayout()

        # Model file selection
        self.model_label = QLabel("Select YOLO Model (.pt): Not selected")
        layout.addWidget(self.model_label)
        self.model_button = QPushButton("Browse Model")
        self.model_button.clicked.connect(self.select_model)
        layout.addWidget(self.model_button)

        # Config file selection
        self.config_label = QLabel("Select Config File (.yaml): Not selected")
        layout.addWidget(self.config_label)
        self.config_button = QPushButton("Browse Config")
        self.config_button.clicked.connect(self.select_config)
        layout.addWidget(self.config_button)

        # Training Parameters
        self.epochs_label = QLabel("Epochs:")
        layout.addWidget(self.epochs_label)
        self.epochs_input = QSpinBox()
        self.epochs_input.setValue(20)
        layout.addWidget(self.epochs_input)

        self.batch_label = QLabel("Batch Size:")
        layout.addWidget(self.batch_label)
        self.batch_input = QSpinBox()
        self.batch_input.setValue(8)
        layout.addWidget(self.batch_input)

        self.lr_label = QLabel("Learning Rate:")
        layout.addWidget(self.lr_label)
        self.lr_input = QDoubleSpinBox()
        self.lr_input.setDecimals(6)
        self.lr_input.setValue(0.001)
        layout.addWidget(self.lr_input)

        # Train Button
        self.train_button = QPushButton("Start Training")
        self.train_button.clicked.connect(self.start_training)
        layout.addWidget(self.train_button)

        self.setLayout(layout)

        self.model_path = None
        self.config_path = None

    def select_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select YOLO Model", "", "YOLO Model (*.pt)")
        if file_path:
            self.model_path = file_path
            self.model_label.setText(f"Selected Model: {os.path.basename(file_path)}")

    def select_config(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Config File", "", "YAML Files (*.yaml)")
        if file_path:
            self.config_path = file_path
            self.config_label.setText(f"Selected Config: {os.path.basename(file_path)}")

    def start_training(self):
        if not self.model_path or not self.config_path:
            self.config_label.setText("Error: Select both Model and Config files!")
            return

        model = YOLO(self.model_path)
        model.train(
            data=self.config_path,
            epochs=self.epochs_input.value(),
            imgsz=640,
            device="cuda",  # Use 'cpu' if GPU is unavailable
            lr0=self.lr_input.value(),
            batch=self.batch_input.value(),
            workers=0,
            patience=10,
        )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YOLOTrainer()
    window.show()
    sys.exit(app.exec())
