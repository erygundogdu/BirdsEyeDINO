from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class ProgressRing(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(142, 142)
        self.percent = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = self.rect().adjusted(7, 7, -7, -7)
        painter.setPen(QPen(QColor("#283643"), 7))
        painter.drawEllipse(bounds)
        progress_pen = QPen(QColor("#75efd1"), 7)
        progress_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(progress_pen)
        painter.drawArc(bounds, 90*16, -round(360*16*(self.percent if self.percent is not None else 12)/100))
        painter.setPen(QColor("#edf5fb"))
        painter.setFont(QFont("Segoe UI", 24))
        text = "…" if self.percent is None else f"{self.percent}%"
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)


class ProcessingView(QWidget):
    def __init__(self, reopening):
        super().__init__()
        row = QHBoxLayout(self)
        row.addStretch()
        stack = QVBoxLayout()
        stack.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stack.setSpacing(17)
        row.addLayout(stack)
        row.addStretch()
        title = QLabel("Opening Project" if reopening else "Processing Reference Dataset")
        title.setObjectName("heading")
        stack.addWidget(title, alignment=Qt.AlignmentFlag.AlignCenter)
        self.ring = ProgressRing()
        stack.addWidget(self.ring, alignment=Qt.AlignmentFlag.AlignCenter)
        self.stage = QLabel("Preparing…", alignment=Qt.AlignmentFlag.AlignCenter)
        self.count = QLabel("", alignment=Qt.AlignmentFlag.AlignCenter)
        self.count.setObjectName("muted")
        stack.addWidget(self.stage)
        stack.addWidget(self.count)
        self.cancel = QPushButton("Cancel")
        stack.addWidget(self.cancel, alignment=Qt.AlignmentFlag.AlignCenter)

    def progress(self, stage, done, total):
        self.stage.setText(stage)
        self.count.setText(f"{done:,} / {total:,} instances" if total else "")
        self.ring.percent = int(done*100/total) if total else None
        self.ring.update()
