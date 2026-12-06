import math

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QHBoxLayout, QLabel, QScrollArea,
                               QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget)


def heat_color(value):
    colors = (QColor("#4b377c"), QColor("#1c293e"), QColor("#65ddbf"))
    value = max(-1, min(1, value))
    lo, hi = colors[:2] if value < 0 else colors[1:]
    blend = value + 1 if value < 0 else value
    return QColor.fromRgbF(*(a + (b-a)*blend for a, b in zip(lo.getRgbF()[:3], hi.getRgbF()[:3])))


class Heatmap(QWidget):
    def __init__(self, bank, classes):
        super().__init__()
        self.matrix, self.ids, self.classes = bank.similarities, bank.ids, classes
        self.counts = bank.counts
        self.offset = 39
        self.cell = max(19, min(59, 600//len(self.ids)))
        side = self.offset + len(self.ids)*self.cell
        self.setFixedSize(side+16, side+58)
        self.setMouseTracking(True)

    def paintEvent(self, event):
        painter = QPainter(self)
        cell, offset = self.cell, self.offset
        painter.setPen(QColor("#a5b5c5"))
        for index, idx in enumerate(self.ids):
            label = str(idx)
            pos = offset + index*cell
            painter.drawText(QRect(pos, 0, cell, offset), Qt.AlignmentFlag.AlignCenter, label)
            painter.drawText(QRect(0, pos, offset, cell), Qt.AlignmentFlag.AlignCenter, label)
        for i, row in enumerate(self.matrix):
            for j, value in enumerate(row):
                r = QRect(offset+j*cell, offset+i*cell, cell-1, cell-1)
                color = heat_color(value) if self.counts[i] and self.counts[j] else QColor("#222b37")
                painter.fillRect(r, color)
                if cell >= 37 and self.counts[i] and self.counts[j]:
                    painter.setPen(QColor("#112824" if color.lightness() > 133 else "#edf5fb"))
                    painter.drawText(r, Qt.AlignmentFlag.AlignCenter, f"{value:.2f}")
        y = offset + len(self.ids)*cell + 13
        width = len(self.ids)*cell
        grad = QLinearGradient(offset, y, offset+width, y)
        for position in (0., .5, 1.):
            grad.setColorAt(position, heat_color(2*position-1))
        painter.fillRect(QRect(offset, y, width, 8), grad)
        painter.setPen(QColor("#a5b5c5"))
        painter.drawText(QRect(offset, y+11, width, 20), Qt.AlignmentFlag.AlignLeft, "−1")
        painter.drawText(QRect(offset, y+11, width, 20), Qt.AlignmentFlag.AlignHCenter, "0")
        painter.drawText(QRect(offset, y+11, width, 20), Qt.AlignmentFlag.AlignRight, "+1")

    def mouseMoveEvent(self, event):
        col = math.floor((event.position().x()-self.offset)/self.cell)
        row = math.floor((event.position().y()-self.offset)/self.cell)
        if 0 <= row < len(self.ids) and 0 <= col < len(self.ids):
            a, b = str(self.ids[row]), str(self.ids[col])
            score = f"Cosine similarity {self.matrix[row, col]:.4f}" if self.counts[row] and self.counts[col] else "No reference instances"
            QToolTip.showText(event.globalPosition().toPoint(),
                              f"{a} · {self.classes[a]}\n{b} · {self.classes[b]}\n{score}", self)
        else:
            QToolTip.hideText()


class AnalysisView(QWidget):
    def __init__(self, bank, classes):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 20)
        stats = QHBoxLayout()
        for name, value in (("Reference instances", len(bank.features)), ("Classes", len(bank.ids)),
                            ("Embedding dimension", bank.features.shape[1])):
            card = QWidget()
            card.setObjectName("panel")
            inner = QVBoxLayout(card)
            title = QLabel(f"{value:,}")
            title.setObjectName("heading")
            inner.addWidget(title)
            inner.addWidget(QLabel(name))
            stats.addWidget(card, 1)
        layout.addLayout(stats)
        content = QHBoxLayout()
        layout.addLayout(content, 1)
        left, right = QVBoxLayout(), QVBoxLayout()
        content.addLayout(left, 3)
        content.addLayout(right, 2)
        left.addWidget(QLabel("Class centroid cosine similarity"))
        right.addWidget(QLabel("Class distribution"))
        scroller = QScrollArea()
        scroller.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        scroller.setWidget(Heatmap(bank, classes))
        left.addWidget(scroller)
        table = QTableWidget(len(bank.ids), 3)
        table.setHorizontalHeaderLabels(["Class ID", "Class name", "Instances"])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for i, (idx, count) in enumerate(zip(bank.ids, bank.counts)):
            for j, text in enumerate((str(idx), classes[str(idx)], f"{count:,}")):
                table.setItem(i, j, QTableWidgetItem(text))
        right.addWidget(table)
