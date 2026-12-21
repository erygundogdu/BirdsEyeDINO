from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from core.project import clip_box


def image_pixmap(image):
    h, w = image.shape[:2]
    return QPixmap.fromImage(QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888))


def rectangle(box):
    x1, y1, x2, y2 = box
    return QRectF(x1, y1, x2-x1, y2-y1)


class ImageCanvas(QGraphicsView):
    selected = Signal(object)
    drawn = Signal(object)
    changed = Signal(object, object)
    prompted = Signal(object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setBackgroundBrush(QColor("#0b0f16"))
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.instances = []
        self.names = {}
        self.proposals = {}
        self.show_predictions = False
        self.current = self.mask_item = self.drag = self.pan = self.preview = None
        self.draw_mode = False
        self.width_px = self.height_px = 0
        self.zoomed = False

    def load(self, image):
        self.scene().clear()
        self.mask_item = self.current = self.drag = self.preview = None
        self.pan = None
        self.viewport().unsetCursor()
        self.instances = []
        self.width_px = self.height_px = 0
        if image is not None:
            self.height_px, self.width_px = image.shape[:2]
            self.scene().addPixmap(image_pixmap(image))
        self.setSceneRect(0, 0, self.width_px, self.height_px)
        self.fit()
        self.viewport().update()

    def fit(self):
        self.zoomed = False
        self.resetTransform()
        if self.width_px:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.zoomed:
            self.fit()

    def wheelEvent(self, event):
        if self.width_px:
            factor = 1.18 ** (event.angleDelta().y() / 120)
            if .015 < self.transform().m11() * factor < 32:
                self.scale(factor, factor)
                self.zoomed = True
                self.viewport().update()

    def drawForeground(self, painter, rect):
        scale = self.transform().m11()
        font = painter.font()
        font.setPixelSize(12)
        for instance in self.instances:
            selected = instance is self.current
            editing = self.drag and self.drag[0] in ("move", "resize")
            box = self.preview if selected and editing and self.preview is not None else instance.box
            color = QColor("#75efd1" if selected else "#59bcae" if instance.class_id is not None else "#e8b176")
            proposal = self.proposals.get(instance.box) if instance.class_id is None else None
            if proposal and self.show_predictions and not selected:
                color = QColor({0: "#c8a1ff", 1: "#72caff", 2: "#ffb354"}.get(proposal[0], "#e8b176"))
            if proposal and proposal[1]:
                color = QColor("#ff91b2" if selected else "#ff437c")
            pen = QPen(color, 2 if selected else 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rectangle(box))
            if selected:
                painter.setBrush(color)
                for x, y in self.corners(box):
                    painter.drawRect(QRectF(x-3/scale, y-3/scale, 6/scale, 6/scale))
            show_title = len(self.instances) <= 24 or (box[2]-box[0])*scale >= 68
            if instance.class_id is not None or selected or (proposal and self.show_predictions and show_title):
                title = self.names.get(str(instance.class_id), "Unconfirmed")
                if proposal:
                    title = self.names[str(proposal[0])] + "?"
                    if proposal[1]:
                        title += " · Review"
                point = painter.transform().map(QPointF(box[0], box[1]))
                painter.save()
                painter.resetTransform()
                painter.setFont(font)
                width = painter.fontMetrics().horizontalAdvance(title)+12
                label_y = point.y()-20 if point.y() >= 20 else point.y()+2
                label = QRectF(point.x(), label_y, width, 18)
                painter.fillRect(label, QColor("#141b25"))
                painter.setPen(color)
                painter.drawText(label.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter, title)
                painter.restore()
        if self.drag and self.drag[0] == "draw" and self.preview:
            pen = QPen(QColor("#75efd1"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rectangle(self.preview))

    @staticmethod
    def corners(box):
        x1, y1, x2, y2 = box
        return [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]

    def show_mask(self, mask):
        if self.mask_item is not None:
            self.scene().removeItem(self.mask_item)
            self.mask_item = None
        if mask is not None:
            import numpy as np

            x, y, values = mask
            h, w = values.shape
            overlay = np.empty((h, w, 4), np.uint8)
            overlay[:, :, :3] = (75, 233, 196)
            overlay[:, :, 3] = values.astype(np.uint8) * 105
            pixmap = QPixmap.fromImage(QImage(overlay.data, w, h, w*4, QImage.Format.Format_RGBA8888))
            self.mask_item = self.scene().addPixmap(pixmap)
            self.mask_item.setPos(x, y)

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self.pan = pos
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.width_px:
            return
        p = self.mapToScene(pos)
        if self.draw_mode and self.sceneRect().contains(p):
            self.drag = ("draw", p, None)
            return
        if self.current:
            for i, (x, y) in enumerate(self.corners(self.current.box)):
                if (self.mapFromScene(QPointF(x, y)) - pos).manhattanLength() <= 12:
                    self.drag = ("resize", p, i)
                    return
        if not self.sceneRect().contains(p):
            return
        candidates = [instance for instance in self.instances if rectangle(instance.box).contains(p)]
        if candidates:
            target = min(candidates, key=lambda i: rectangle(i.box).width()*rectangle(i.box).height())
            if target is not self.current:
                self.selected.emit(target)
            self.drag = ("move", p, None)
        else:
            self.drag = ("point", p, None)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self.pan is not None:
            delta = pos - self.pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self.pan = pos
            return
        if not self.drag:
            return
        mode, start, corner = self.drag
        p = self.mapToScene(pos)
        if mode == "point" or (self.mapFromScene(start)-pos).manhattanLength() < 3:
            self.preview = None
        elif mode == "draw":
            self.preview = self.sorted_box(start, p)
        elif mode == "resize":
            x, y = self.corners(self.current.box)[3-corner]
            self.preview = self.sorted_box(QPointF(x, y), p)
        elif mode == "move":
            x1, y1, x2, y2 = self.current.box
            dx = min(max(p.x()-start.x(), -x1), self.width_px-x2)
            dy = min(max(p.y()-start.y(), -y1), self.height_px-y2)
            self.preview = (x1+dx, y1+dy, x2+dx, y2+dy)
        self.viewport().update()

    def sorted_box(self, a, b):
        return clip_box((min(a.x(), b.x()), min(a.y(), b.y()), max(a.x(), b.x()), max(a.y(), b.y())),
                        self.width_px, self.height_px)

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self.pan = None
            self.viewport().unsetCursor()
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.drag:
            return
        mode, point, _ = self.drag
        box = self.preview
        self.drag = self.preview = None
        if mode == "point" and (event.position().toPoint()-self.mapFromScene(point)).manhattanLength() < 6:
            self.prompted.emit((point.x(), point.y()))
        elif box and box[2]-box[0] >= 1 and box[3]-box[1] >= 1:
            if mode == "draw":
                self.drawn.emit(box)
            elif self.current and box != self.current.box:
                self.changed.emit(self.current, box)
        self.viewport().update()
