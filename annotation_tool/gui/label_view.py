from collections import OrderedDict

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget)

from core.feature_extractor import crop_instance
from core.project import Instance
from gui.image_canvas import ImageCanvas, image_pixmap


class LabelView(QWidget):
    def __init__(self, engine, keys, annotated, submit):
        super().__init__()
        self.engine, self.project, self.submit = engine, engine.project, submit
        self.annotated = annotated
        self.names = self.project.settings["classes"]
        self.key = self.image = self.instance = None
        self.generation = 0
        self.selection = 0
        self.detecting = False
        self.point_pending = False
        self.drafts = OrderedDict()
        self.current_mask = None
        self.mask_pending = None
        self.items = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        splitter = QSplitter()
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter)

        left, row = self.panel("Image Browser")
        left.setMinimumWidth(190)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search filenames…")
        self.browser = QListWidget()
        self.browser.setUniformItemSizes(True)
        self.browser.setAlternatingRowColors(True)
        row.addWidget(self.search)
        row.addWidget(self.browser, 1)
        nav = QHBoxLayout()
        for title, step in (("Previous", -1), ("Next", 1)):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, n=step: self.navigate(n))
            nav.addWidget(button)
        row.addLayout(nav)
        self.image_count = QLabel(f"{len(keys):,} images")
        self.image_count.setObjectName("muted")
        row.addWidget(self.image_count)
        splitter.addWidget(left)

        center, row = self.panel()
        center.setMinimumWidth(330)
        tools = QHBoxLayout()
        self.filename = QLabel("Select an image")
        self.filename.setMinimumWidth(0)
        self.filename.setWordWrap(True)
        self.filename.setObjectName("panelTitle")
        tools.addWidget(self.filename, 1)
        self.draw = QPushButton("Draw Box")
        self.draw.setCheckable(True)
        self.draw.setToolTip("B · Drag to draw a bounding box")
        fit = QPushButton("Fit")
        fit.setToolTip("F · Fit image to canvas")
        tools.addWidget(self.draw)
        tools.addWidget(fit)
        row.addLayout(tools)
        self.canvas = ImageCanvas()
        self.canvas.names = self.names
        row.addWidget(self.canvas, 1)
        self.status = QLabel("Wheel to zoom · Middle or right drag to pan")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        row.addWidget(self.status)
        splitter.addWidget(center)

        right, row = self.panel("Instance Inspector")
        right.setMinimumWidth(255)
        self.crop = QLabel("Select a bounding box", alignment=Qt.AlignmentFlag.AlignCenter)
        self.crop.setObjectName("crop")
        self.crop.setFixedHeight(148)
        row.addWidget(self.crop)
        self.coords = QLabel("—")
        self.coords.setObjectName("muted")
        self.coords.setWordWrap(True)
        row.addWidget(self.coords)
        heading = QLabel("KNN suggestion")
        heading.setObjectName("muted")
        self.suggestion = QLabel("—")
        self.suggestion.setWordWrap(True)
        row.addWidget(heading)
        row.addWidget(self.suggestion)
        row.addWidget(QLabel("Assigned class"))
        self.classes = QComboBox()
        self.classes.setPlaceholderText("Choose a class")
        for idx in sorted(self.names, key=int):
            self.classes.addItem(f"{idx} · {self.names[idx]}", int(idx))
        row.addWidget(self.classes)
        actions = QHBoxLayout()
        self.accept = QPushButton("Accept")
        self.accept.setObjectName("primary")
        self.delete = QPushButton("Delete")
        actions.addWidget(self.accept)
        actions.addWidget(self.delete)
        row.addLayout(actions)
        self.mask = QPushButton("Show Mask")
        self.mask.setCheckable(True)
        row.addWidget(self.mask)
        row.addStretch()
        note = QLabel("Click outside a box to prompt SAM. Drag a box to move it or drag a corner to resize.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        row.addWidget(note)
        splitter.addWidget(right)
        splitter.setSizes([230, 740, 290])
        splitter.setStretchFactor(1, 1)

        self.search.textChanged.connect(self.filter)
        self.browser.currentItemChanged.connect(self.open_item)
        self.canvas.selected.connect(self.select)
        self.canvas.changed.connect(self.move_box)
        self.canvas.drawn.connect(self.add_box)
        self.canvas.prompted.connect(self.prompt)
        self.draw.toggled.connect(self.draw_mode)
        fit.clicked.connect(self.canvas.fit)
        self.accept.clicked.connect(self.accept_class)
        self.delete.clicked.connect(self.delete_box)
        self.mask.toggled.connect(self.show_mask)
        self.classes.currentIndexChanged.connect(self.update_actions)
        for sequence, action in (("Alt+Left", lambda: self.navigate(-1)), ("Alt+Right", lambda: self.navigate(1)),
                                 ("B", self.draw.click), ("F", self.canvas.fit), ("Delete", self.delete_box)):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)
        self.update_actions()
        for key in keys:
            item = QListWidgetItem(self.item_text(key))
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(key)
            self.items[key] = item
            self.browser.addItem(item)
        self.browser.setCurrentRow(0)

    @staticmethod
    def panel(title=None):
        widget = QFrame()
        widget.setObjectName("panel")
        layout = QVBoxLayout(widget)
        layout.setSpacing(11)
        layout.setContentsMargins(12, 12, 12, 12)
        if title:
            label = QLabel(title)
            label.setObjectName("panelTitle")
            layout.addWidget(label)
        return widget, layout

    def item_text(self, key):
        return ("✓  " if key in self.annotated else "○  ") + key

    def filter(self, search):
        for key, item in self.items.items():
            item.setHidden(search.casefold() not in key.casefold())

    def navigate(self, step):
        row = self.browser.currentRow()
        for i in range(row+step, -1 if step < 0 else self.browser.count(), step):
            if not self.browser.item(i).isHidden():
                self.browser.setCurrentRow(i)
                break

    def message(self, text):
        self.status.setText(text)
        self.status.setToolTip(text)

    def queue(self, operation, done, error=None, priority=1, valid=None):
        generation = self.generation

        def active():
            return self.generation == generation and (valid is None or valid())

        def run(progress):
            if active():
                return operation()

        def finish(value):
            if active():
                done(value)

        def failed(reason):
            if active():
                (error or self.message)(reason)

        self.submit(run, finish, failed, priority=priority)

    def open_item(self, item, previous=None):
        if item is None:
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if key == self.key:
            return
        self.generation += 1
        self.key = key
        self.image = None
        self.detecting = self.point_pending = False
        self.canvas.load(None)
        self.select(None)
        self.filename.setText(key)
        self.message("Opening image…")
        self.update_actions()
        self.queue(lambda: self.engine.open_image(key), self.image_loaded, priority=3)

    def image_loaded(self, result):
        image, saved = result
        self.image = image
        self.canvas.load(image)
        key = self.key
        if key in self.drafts:
            self.drafts.move_to_end(key)
            self.image_ready(self.drafts[key])
        elif saved is not None:
            self.image_ready(saved)
        else:
            self.message("Detecting objects…")
            self.detecting = True
            self.queue(lambda: self.engine.detect(key, image), self.image_ready, self.detection_failed)
        self.update_actions()

    def detection_failed(self, error):
        self.detecting = False
        self.update_actions()
        self.message(error)

    def image_ready(self, instances):
        self.detecting = False
        self.canvas.instances = instances
        self.remember_instances()
        self.refresh()
        self.precompute([i.box for i in instances])

    def remember_instances(self):
        self.drafts[self.key] = self.canvas.instances
        self.drafts.move_to_end(self.key)
        if len(self.drafts) > 128:
            self.drafts.popitem(last=False)

    def precompute(self, boxes):
        if not boxes:
            return
        key, image = self.key, self.image
        self.queue(lambda: self.engine.embed(key, image, boxes[:8]), lambda _: self.precompute(boxes[8:]), priority=-1)

    def refresh(self):
        count = len(self.canvas.instances)
        confirmed = sum(i.class_id is not None for i in self.canvas.instances)
        h, w = self.image.shape[:2]
        self.message(f"{w:,} × {h:,} px    ·    {count} boxes    ·    {confirmed} confirmed")
        self.canvas.viewport().update()
        self.update_actions()

    def draw_mode(self, enabled):
        self.canvas.draw_mode = enabled
        self.draw.setText("Drawing Box" if enabled else "Draw Box")

    def update_actions(self, *_):
        enabled = self.instance is not None and self.image is not None and not self.detecting
        self.draw.setEnabled(self.image is not None and not self.detecting)
        self.classes.setEnabled(enabled)
        self.accept.setEnabled(enabled and self.classes.currentIndex() >= 0)
        self.delete.setEnabled(enabled)
        self.mask.setEnabled(enabled)

    def select(self, instance, existing_mask=None):
        self.selection += 1
        token = self.selection
        self.instance = self.canvas.current = instance
        self.canvas.show_mask(None)
        self.current_mask = existing_mask
        self.mask_pending = None
        self.mask.blockSignals(True)
        self.mask.setChecked(existing_mask is not None)
        self.mask.blockSignals(False)
        self.crop.clear()
        self.suggestion.setText("Computing…" if instance else "—")
        if instance is None:
            self.coords.setText("—")
            self.crop.setText("Select a bounding box")
            self.classes.setCurrentIndex(-1)
        else:
            box = instance.box
            self.coords.setText("XYXY    " + "  ·  ".join(f"{c:.1f}" for c in box))
            preview = crop_instance(self.image, box)
            h, w = preview.shape[:2]
            scale = min(1, max(120, self.crop.width()-10)/w, (self.crop.height()-10)/h)
            if scale < 1:
                preview = cv2.resize(preview, (max(1, round(w*scale)), max(1, round(h*scale))),
                                     interpolation=cv2.INTER_AREA)
            self.crop.setPixmap(image_pixmap(preview.copy(order="C")))
            self.classes.setCurrentIndex(self.classes.findData(instance.class_id) if instance.class_id is not None else -1)
            key, image = self.key, self.image
            self.queue(lambda: self.engine.suggest(key, image, box), self.show_suggestions, self.suggestion_failed,
                       priority=2, valid=lambda: self.selection == token)
            if existing_mask is not None:
                self.canvas.show_mask(existing_mask)
        self.canvas.viewport().update()
        self.update_actions()

    def show_suggestions(self, suggestions):
        knn, confidence = suggestions
        self.suggestion.setText(f"{knn} · {self.names[str(knn)]}\nVoting confidence {confidence:.1%}")
        if self.classes.currentIndex() < 0:
            self.classes.setCurrentIndex(self.classes.findData(knn))

    def suggestion_failed(self, error):
        self.suggestion.setText("Unavailable")
        self.message(error)

    def add_box(self, box, mask=None):
        if self.detecting or self.image is None:
            return
        new = Instance(box)
        self.canvas.instances.append(new)
        self.remember_instances()
        self.draw.setChecked(False)
        self.select(new, mask)
        self.refresh()

    def prompt(self, point):
        if self.detecting or self.point_pending or self.image is None:
            return
        self.point_pending = True
        self.message("Segmenting clicked object…")
        key, image, selection = self.key, self.image, self.selection

        def result(value):
            self.point_pending = False
            box, mask = value
            if self.selection == selection:
                self.add_box(box, mask)
            else:
                self.canvas.instances.append(Instance(box))
                self.remember_instances()
                self.precompute([box])
                self.refresh()

        def failed(error):
            self.point_pending = False
            self.message(error)

        self.queue(lambda: self.engine.segment(key, image, point=point), result, failed, priority=2)

    def show_mask(self, enabled):
        if not enabled:
            self.canvas.show_mask(None)
            return
        if self.current_mask is not None:
            self.canvas.show_mask(self.current_mask)
            return
        if self.instance is None or self.mask_pending == self.selection:
            return
        token, key, image, box = self.selection, self.key, self.image, self.instance.box
        self.mask_pending = token
        self.message("Segmenting selected box…")

        def result(value):
            self.mask_pending = None
            self.current_mask = value[1]
            if self.mask.isChecked():
                self.canvas.show_mask(self.current_mask)
            self.refresh()

        def failed(error):
            self.mask_pending = None
            self.mask.setChecked(False)
            self.message(error)

        self.queue(lambda: self.engine.segment(key, image, box=box), result, failed,
                   priority=2, valid=lambda: self.selection == token)

    def save(self):
        key, image = self.key, self.image
        instances = [Instance(row.box, row.class_id) for row in self.canvas.instances if row.class_id is not None]
        try:
            h, w = image.shape[:2]
            content = self.project.save_labels(key, instances, w, h)
        except OSError as error:
            QMessageBox.warning(self, "Could Not Save Annotations", str(error))
            return False
        self.annotated.add(key)
        self.items[key].setText(self.item_text(key))
        generation = self.generation

        def failed(error):
            if self.generation == generation:
                self.message(f"Label saved. Could not update KNN examples: {error}")

        self.submit(lambda _: self.engine.learn(key, image, instances, content),
                    lambda _: None, failed, priority=4)
        return True

    def accept_class(self):
        if self.instance is None or self.classes.currentIndex() < 0:
            return
        previous = self.instance.class_id
        self.instance.class_id = self.classes.currentData()
        if not self.save():
            self.instance.class_id = previous
        self.refresh()

    def move_box(self, instance, box):
        previous = instance.box
        instance.box = box
        if instance.class_id is not None and not self.save():
            instance.box = previous
            return
        self.select(instance)
        self.refresh()

    def delete_box(self):
        if self.instance is None:
            return
        rows = self.canvas.instances
        index = rows.index(self.instance)
        removed = rows.pop(index)
        if removed.class_id is not None and not self.save():
            rows.insert(index, removed)
            return
        self.select(None)
        self.refresh()
