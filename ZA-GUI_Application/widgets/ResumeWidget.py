from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QCheckBox, QPushButton, QLineEdit, QFileDialog, QSizePolicy
)
from PyQt6.QtCore import Qt

class ResumeWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        hlayout = QHBoxLayout(self)
        hlayout.setContentsMargins(0, 0, 0, 0)
        hlayout.setSpacing(6)

        self.checkbox = QCheckBox("Resume from last.pt checkpoint")
        self.checkbox.stateChanged.connect(self._on_checkbox)
        hlayout.addWidget(self.checkbox)

        self.path_input = QLineEdit()
        self.path_input.setReadOnly(True)
        self.path_input.setPlaceholderText("No checkpoint (.pt) selected")
        self.path_input.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.path_input.setEnabled(False)
        self.path_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        hlayout.addWidget(self.path_input)

        self.browse_btn = QPushButton("Browse")
        self.browse_btn.setEnabled(False)
        self.browse_btn.clicked.connect(self.browse)
        hlayout.addWidget(self.browse_btn)

    def _on_checkbox(self):
        enabled = self.checkbox.isChecked()
        self.path_input.setEnabled(enabled)
        self.browse_btn.setEnabled(enabled)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO Checkpoint (.pt)", "", "YOLO Checkpoint (*.pt)")
        if path:
            self.path_input.setText(path)

    def is_checked(self):
        return self.checkbox.isChecked()

    def get_resume_path(self):
        return self.path_input.text().strip() if self.is_checked() and self.path_input.text().strip() else ""

    def set_checked(self, checked):
        self.checkbox.setChecked(bool(checked))
        self._on_checkbox()

    def set_resume_path(self, path):
        self.path_input.setText(path or "")

    def reset(self):
        self.set_checked(False)
        self.set_resume_path("")
