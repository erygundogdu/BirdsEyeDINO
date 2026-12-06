from threading import Event

from PySide6.QtCore import QThreadPool, QTimer, Qt
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QTabWidget, QVBoxLayout, QWidget)

from core.project import Project
from core.workers import Engine, Job
from gui.analysis_view import AnalysisView
from gui.label_view import LabelView
from gui.processing_dialog import ProcessingView
from gui.project_dialog import ProjectDialog


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DINO Annotator")
        self.resize(1330, 830)
        self.setMinimumSize(920, 620)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.jobs = {}
        self.cancelled = Event()
        self.label_view = None
        self.closing = False
        self.welcome()

    def submit(self, operation, done, error, progress=None, priority=0):
        job = Job(operation)
        job_id = id(job)
        # Keep the signal sender alive until the queued completion reaches Qt.
        self.jobs[job_id] = job

        def complete(callback, value):
            try:
                callback(value)
            finally:
                self.jobs.pop(job_id, None)

        job.signals.result.connect(lambda value: complete(done, value), Qt.ConnectionType.QueuedConnection)
        job.signals.error.connect(lambda value: complete(error, value), Qt.ConnectionType.QueuedConnection)
        if progress is not None:
            job.signals.progress.connect(progress, Qt.ConnectionType.QueuedConnection)
        self.pool.start(job, priority)

    def welcome(self):
        self.setWindowTitle("DINO Annotator")
        page = QWidget()
        row = QHBoxLayout(page)
        row.addStretch()
        card = QWidget()
        card.setObjectName("welcome")
        card.setFixedWidth(430)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(36, 35, 36, 35)
        layout.setSpacing(14)
        title = QLabel("DINO Annotator")
        title.setObjectName("hero")
        layout.addWidget(title)
        subtitle = QLabel("Object annotation for aerial imagery")
        subtitle.setObjectName("muted")
        layout.addWidget(subtitle)
        layout.addSpacing(13)
        new = QPushButton("New Project")
        new.setObjectName("primary")
        new.setMinimumHeight(40)
        new.clicked.connect(self.new_project)
        open_button = QPushButton("Open Project")
        open_button.setMinimumHeight(40)
        open_button.clicked.connect(self.open_project)
        layout.addWidget(new)
        layout.addWidget(open_button)
        row.addWidget(card, alignment=Qt.AlignmentFlag.AlignVCenter)
        row.addStretch()
        self.setCentralWidget(page)

    def new_project(self):
        dialog = ProjectDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.prepare(dialog.project)

    def open_project(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "Project configuration (*.json)")
        if filename:
            try:
                project = Project.load(filename)
            except (ValueError, OSError) as error:
                QMessageBox.warning(self, "Could Not Open Project", str(error))
                return
            self.prepare(project, reopening=True)

    def prepare(self, project, reopening=False):
        self.cancelled = Event()
        cancel = self.cancelled
        view = ProcessingView(reopening)
        self.setCentralWidget(view)
        engine = Engine(project)

        def abort():
            cancel.set()
            view.cancel.setEnabled(False)
            view.stage.setText("Cancelling…")

        def update(stage, done, total):
            if not cancel.is_set():
                view.progress(stage, done, total)

        def ready(result):
            if self.closing:
                return
            if cancel.is_set() or result is None:
                self.welcome()
                return
            self.open_workspace(engine, *result)

        def failed(error):
            if self.closing:
                return
            if not cancel.is_set():
                QMessageBox.warning(self, "Could Not Prepare Project", error)
            self.welcome()

        view.cancel.clicked.connect(abort)
        self.submit(lambda progress: engine.prepare(progress, cancel), ready, failed, update)

    def open_workspace(self, engine, keys, annotated):
        self.setWindowTitle(f"{engine.settings['name']} · DINO Annotator")
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        top.setContentsMargins(19, 10, 16, 0)
        title = QLabel(engine.settings["name"])
        title.setObjectName("panelTitle")
        top.addWidget(title, 1)
        close = QPushButton("Close Project")
        close.clicked.connect(self.close_project)
        top.addWidget(close)
        layout.addLayout(top)
        tabs = QTabWidget()
        self.label_view = LabelView(engine, keys, annotated, self.submit)
        tabs.addTab(self.label_view, "Label")
        tabs.addTab(AnalysisView(engine.bank, engine.settings["classes"]), "Analysis")
        layout.addWidget(tabs, 1)
        self.setCentralWidget(page)

    def close_project(self):
        self.label_view.generation += 1
        self.label_view = None
        self.welcome()

    def closeEvent(self, event):
        self.cancelled.set()
        if self.label_view is not None:
            self.label_view.generation += 1
        self.pool.clear()
        if self.pool.activeThreadCount():
            self.closing = True
            self.centralWidget().setEnabled(False)
            self.setWindowTitle("Finishing background work…")
            event.ignore()
            QTimer.singleShot(175, self.close)
            return
        event.accept()
