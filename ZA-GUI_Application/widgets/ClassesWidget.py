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

        # 6 columns: Index, Class ID, Class Name, Weight, Oversample, Delete
        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(["Index", "Class ID", "Class Name", "Weight", "Oversample", "Delete"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.SelectedClicked)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self.table)
    
    def validate_rows(self):
        seen_ids = set()
        for i in range(self.table.rowCount()):
            id_item = self.table.item(i, 1)
            name_item = self.table.item(i, 2)
            is_valid = True

            # Check if ID is valid integer and unique
            try:
                id_val = int(id_item.text())
                if id_val in seen_ids:
                    is_valid = False
                seen_ids.add(id_val)
                id_item.setBackground(Qt.GlobalColor.white)
            except Exception:
                is_valid = False
                id_item.setBackground(Qt.GlobalColor.red)

            # Empty name
            if not name_item.text().strip():
                is_valid = False
                name_item.setBackground(Qt.GlobalColor.red)
            else:
                name_item.setBackground(Qt.GlobalColor.white)
            
            # Highlight whole row if invalid
            color = Qt.GlobalColor.white if is_valid else Qt.GlobalColor.red
            for col in range(self.table.columnCount()):
                item = self.table.item(i, col)
                if item:
                    item.setBackground(color)

    def add_class_row(self, class_id="", name="", weight="1.0", oversample="1.0"):
        idx = self.table.rowCount()
        self.table.insertRow(idx)

        # Index (read-only)
        idx_item = QTableWidgetItem(str(idx+1))
        idx_item.setFlags(idx_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
        idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(idx, 0, idx_item)

        # Class ID (editable)
        class_id_item = QTableWidgetItem(str(class_id if class_id != "" else idx))
        class_id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(idx, 1, class_id_item)

        # Class Name (editable)
        name_item = QTableWidgetItem(name)
        name_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(idx, 2, name_item)

        # Weight (editable, default 1.0)
        w_item = QTableWidgetItem(str(weight))
        w_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(idx, 3, w_item)

        # Oversample (editable, default 1.0)
        o_item = QTableWidgetItem(str(oversample))
        o_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(idx, 4, o_item)

        # Delete button (QPushButton is always centered in cell)
        del_btn = QPushButton("🗑️")
        del_btn.clicked.connect(lambda: self.remove_class_row(idx))
        self.table.setCellWidget(idx, 5, del_btn)

        self.validate_rows()

    def remove_class_row(self, row):
        self.table.removeRow(row)
        self.update_indexes()

        self.validate_rows()

    def update_indexes(self):
        for i in range(self.table.rowCount()):
            idx_item = QTableWidgetItem(str(i+1))
            idx_item.setFlags(idx_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(i, 0, idx_item)
            del_btn = QPushButton("🗑️")
            del_btn.clicked.connect(lambda _, row=i: self.remove_class_row(row))
            self.table.setCellWidget(i, 5, del_btn)

    def get_classes(self):
        out = []
        for i in range(self.table.rowCount()):
            out.append({
                "index": i+1,
                "id": int(self.table.item(i, 1).text()),
                "name": self.table.item(i, 2).text(),
                "weight": float(self.table.item(i, 3).text()),
                "oversample": float(self.table.item(i, 4).text())
            })
        return out

    def clear(self):
        self.table.setRowCount(0)

    def set_classes(self, class_list):
        self.clear()
        for entry in class_list:
            self.add_class_row(
                entry.get("id", ""),
                entry.get("name", ""),
                entry.get("weight", 1.0),
                entry.get("oversample", 1.0),
            )
        
        self.validate_rows()
