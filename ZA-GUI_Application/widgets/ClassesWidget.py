# widgets/ClassesWidget.py

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView
)
from PyQt6.QtCore import Qt

class ClassesWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(0, 0, 0, 0)

        h = QHBoxLayout()
        h.addWidget(QLabel("Classes (edit, add, or remove as needed):", alignment=Qt.AlignmentFlag.AlignLeft))
        self.add_btn = QPushButton("Add Class")
        self.add_btn.clicked.connect(self.add_class_row)
        h.addStretch()
        h.addWidget(self.add_btn)
        layout.addLayout(h)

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

        idx_item = QTableWidgetItem(str(idx+1))
        idx_item.setFlags(idx_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(idx, 0, idx_item)

        name_item = QTableWidgetItem(name)
        self.table.setItem(idx, 1, name_item)

        w_item = QTableWidgetItem(str(weight))
        self.table.setItem(idx, 2, w_item)

        o_item = QTableWidgetItem(str(oversample))
        self.table.setItem(idx, 3, o_item)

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
            del_btn = QPushButton("🗑️")
            del_btn.clicked.connect(lambda _, row=i: self.remove_class_row(row))
            self.table.setCellWidget(i, 4, del_btn)

    def get_classes(self):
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
