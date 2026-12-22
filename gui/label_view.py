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
        self.proposals = getattr(self.project, "proposals", None)
        self.vlm_review = bool(self.project.settings.get("proposal_export"))
        self.multiscale = self.project.settings.get("multiscale", False)
        self.flag_counts = {}
        if self.proposals is not None:
            for key in keys:
                self.count_flags(key)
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
        if self.proposals is not None:
            self.scope = QComboBox()
            self.scope.addItems(["All images", "Margin review", "Small margin review (≤64 px)"])
            self.scope.setToolTip("Batch flags for pending Civil predictions. Small uses the longer box side.")
            if self.vlm_review:
                self.scope.setItemText(1, "Priority review")
                self.scope.setItemText(2, "Small priority boxes (≤64 px)")
                self.scope.setToolTip("Priority boxes were hard to identify visually. All proposals have a class.")
            if self.multiscale:
                self.scope.setToolTip("DINO and CLIP disagree or the top two ensemble scores differ by less than 0.15.")
                self.dataset = QComboBox()
                self.dataset.addItem("All datasets", "")
                for name, prefix in [("DIOR", "YOLODIOR-R/"), ("Bartin", "BARTIN_GEMI_SPLIT/"),
                                     ("ShipRSImageNet", "ShipRSImageNet/")]:
                    self.dataset.addItem(name, prefix)
                self.dataset.currentIndexChanged.connect(self.change_scope)
                row.addWidget(self.dataset)
            row.addWidget(self.scope)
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
        if self.proposals is not None:
            self.predictions = QPushButton("Batch predictions")
            self.predictions.setCheckable(True)
            self.predictions.setToolTip("Show predicted classes with a ? on unconfirmed boxes")
            tools.addWidget(self.predictions)
            self.next_flag = QPushButton("Next flag")
            self.next_flag.setToolTip("Select the next pink review box (Alt+N)")
            tools.addWidget(self.next_flag)
        self.draw = QPushButton("Draw Box")
        self.draw.setCheckable(True)
        self.draw.setToolTip("B · Drag to draw a bounding box")
        fit = QPushButton("Fit")
        fit.setToolTip("F · Fit image to canvas")
        tools.addWidget(self.draw)
        tools.addWidget(fit)
        row.addLayout(tools)
        self.canvas = ImageCanvas()
        if self.proposals is not None:
            self.scope.currentIndexChanged.connect(self.change_scope)
            self.predictions.toggled.connect(self.toggle_predictions)
            if self.vlm_review:
                self.predictions.setText("Ensemble labels" if self.multiscale else "VLM labels")
                self.predictions.setChecked(True)
            self.next_flag.clicked.connect(self.next_flagged)
            shortcut = QShortcut(QKeySequence("Alt+N"), self)
            shortcut.activated.connect(self.next_flagged)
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
        heading = QLabel("DINO + CLIP" if self.multiscale else "KNN suggestion")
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
        first = 0
        if self.proposals is not None:
            self.filter("")
            first = next((i for i, key in enumerate(keys) if self.flag_counts[key][0]), 0)
        self.browser.setCurrentRow(first)

    def count_flags(self, key):
        flags = [small for _, flag, small in self.proposals[key].values() if flag]
        self.flag_counts[key] = (len(flags), sum(flags))

    def toggle_predictions(self, enabled):
        self.canvas.show_predictions = enabled
        self.canvas.viewport().update()

    def change_scope(self, _):
        self.filter(self.search.text())
        if self.browser.currentItem() and self.browser.currentItem().isHidden():
            first = next((item for item in self.items.values() if not item.isHidden()), None)
            if first:
                self.browser.setCurrentItem(first)
        elif self.scope.currentIndex() and self.image is not None:
            self.select_first_flag()

    def flagged(self):
        small_only = self.scope.currentIndex() == 2
        items = self.proposals[self.key]
        return [row for row in self.canvas.instances if row.class_id is None and row.box in items
                and items[row.box][1] and (not small_only or items[row.box][2])]

    def select_first_flag(self):
        flags = self.flagged()
        if flags:
            self.focus_flag(flags[0])

    def focus_flag(self, row):
        self.select(row)
        x1, y1, x2, y2 = row.box
        self.canvas.centerOn((x1+x2)/2, (y1+y2)/2)

    def next_flagged(self):
        if self.image is None:
            return
        flags = set(self.flagged())
        start = self.canvas.instances.index(self.instance) if self.instance in self.canvas.instances else -1
        for row in self.canvas.instances[start+1:]:
            if row in flags:
                self.focus_flag(row)
                return
        column = int(self.scope.currentIndex() == 2)
        for i in range(self.browser.currentRow()+1, self.browser.count()):
            item = self.browser.item(i)
            if not item.isHidden() and self.flag_counts[item.data(Qt.ItemDataRole.UserRole)][column]:
                self.browser.setCurrentRow(i)
                return
        self.message("No later flags in this view.")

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
        if self.flag_counts.get(key, (0,))[0]:
            column = int(self.scope.currentIndex() == 2)
            return f"⚑ {self.flag_counts[key][column]}  {key}"
        return ("✓  " if key in self.annotated else "○  ") + key

    def filter(self, search):
        mode = self.scope.currentIndex() if self.proposals is not None else 0
        visible = flags = 0
        for key, item in self.items.items():
            count = self.flag_counts.get(key, (0, 0))[int(mode == 2)]
            if self.proposals is not None and count:
                item.setText(self.item_text(key))
            hide = search.casefold() not in key.casefold() or (mode > 0 and not count)
            if self.multiscale:
                hide = hide or not key.startswith(self.dataset.currentData())
            item.setHidden(hide)
            if not hide:
                visible += 1
                flags += count
        if self.proposals is not None:
            self.image_count.setText(f"{visible:,} images · {flags:,} flags")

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
        self.queue(lambda: self.engine.open_review_image(key), self.image_loaded, priority=3)

    def image_loaded(self, result):
        image, saved = result
        self.image = image
        self.canvas.load(image)
        key = self.key
        if self.multiscale:
            self.count_flags(key)
            self.items[key].setText(self.item_text(key))
            self.filter(self.search.text())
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
        if self.proposals is not None:
            self.canvas.proposals = self.proposals[self.key]
            self.select_first_flag()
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
        if self.vlm_review:
            self.message(f"{count} boxes   ·   {confirmed} confirmed   ·   {len(self.proposals[self.key])} automatic   ·   ? = automatic")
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
        self.suggestion.setStyleSheet("")
        if instance is None:
            self.coords.setText("—")
            self.crop.setText("Select a bounding box")
            self.classes.setCurrentIndex(-1)
        else:
            box = instance.box
            self.coords.setText("XYXY    " + "  ·  ".join(f"{c:.1f}" for c in box))
            preview = crop_instance(self.image, box)
            h, w = preview.shape[:2]
            limit = 6 if self.proposals is not None else 1
            scale = min(limit, max(120, self.crop.width()-10)/w, (self.crop.height()-10)/h)
            if scale != 1:
                preview = cv2.resize(preview, (max(1, round(w*scale)), max(1, round(h*scale))),
                                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            self.crop.setPixmap(image_pixmap(preview.copy(order="C")))
            self.classes.setCurrentIndex(self.classes.findData(instance.class_id) if instance.class_id is not None else -1)
            if self.vlm_review and instance.class_id is None and box in self.proposals[self.key]:
                self.classes.setCurrentIndex(self.classes.findData(self.proposals[self.key][box][0]))
            key, image = self.key, self.image
            self.queue(lambda: self.engine.suggest(key, image, box), self.show_suggestions, self.suggestion_failed,
                       priority=2, valid=lambda: self.selection == token)
            if existing_mask is not None:
                self.canvas.show_mask(existing_mask)
        self.canvas.viewport().update()
        self.update_actions()

    def show_suggestions(self, suggestions):
        knn, confidence, *details = suggestions
        text = f"{knn} · {self.names[str(knn)]}\nVoting confidence {confidence:.1%}"
        if self.vlm_review and self.instance.box in self.proposals[self.key]:
            proposed = self.proposals[self.key][self.instance.box][0]
            text = f"VLM draft · {self.names[str(proposed)]}\nKNN · " + text
            if self.multiscale:
                text = f"Ensemble | {self.names[str(proposed)]}\nDINO 5-NN | {self.names[str(knn)]} {confidence:.1%}"
                scores = self.engine.multi_details.get(self.instance.box)
                if scores:
                    cosine, mix, vote = scores
                    if self.key.startswith("YOLODIOR-R/"):
                        cosine = [-float("inf"), *cosine[1:]]
                        dino = vote.index(max(vote))
                        text = (f"Ensemble | {self.names[str(proposed)]}\nCivil / Cargo split"
                                f"\nDINO 5-NN | {self.names[str(dino)]} {vote[dino]:.1%}")
                    text += "\nCLIP | " + self.names[str(cosine.index(max(cosine)))]
                    text += "\nMilitary   Civil   Cargo\n" + "   ".join(f"{v:.3f}" for v in mix)
        if not self.multiscale and details and details[2] is not None:
            civil, cargo, gap, flag = details
            text += f"\nCivil {civil:.4f}   Cargo {cargo:.4f}\nCivil − Cargo  {gap:+.4f}"
            if flag:
                text += f"\nReview · margin < {self.project.settings['civil_margin']:.2f}"
            elif not self.vlm_review and self.proposals is not None and self.proposals[self.key].get(self.instance.box, (None, False))[1]:
                text += "\nBatch flag · live vote changed"
            self.suggestion.setStyleSheet("color: #ff91b2;" if flag else "")
        self.suggestion.setText(text)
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
            review = self.project.settings.get("review_source")
            content = self.project.save_labels(key, self.canvas.instances if review else instances, w, h)
        except OSError as error:
            QMessageBox.warning(self, "Could Not Save Annotations", str(error))
            return False
        if review and len(instances) != len(self.canvas.instances):
            self.annotated.discard(key)
        else:
            self.annotated.add(key)
        if self.proposals is not None:
            self.project.update_proposals(key, (i.box for i in self.canvas.instances if i.class_id is None))
            self.canvas.proposals = self.proposals[key]
            self.count_flags(key)
            self.filter(self.search.text())
        self.items[key].setText(self.item_text(key))
        if review and key not in getattr(self.engine, "training_keys", ()):
            return True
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
        transfer = self.vlm_review and instance.class_id is None and previous in self.proposals[self.key]
        if transfer:
            self.proposals[self.key][box] = self.proposals[self.key][previous]
        instance.box = box
        if (instance.class_id is not None or self.project.settings.get("review_source")) and not self.save():
            instance.box = previous
            if transfer and box != previous:
                self.proposals[self.key].pop(box, None)
            return
        self.select(instance)
        self.refresh()

    def delete_box(self):
        if self.instance is None:
            return
        rows = self.canvas.instances
        index = rows.index(self.instance)
        removed = rows.pop(index)
        if (removed.class_id is not None or self.project.settings.get("review_source")) and not self.save():
            rows.insert(index, removed)
            return
        self.select(None)
        self.refresh()
