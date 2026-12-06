import os
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from core.project import Project


class ProjectDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("New Project")
        self.setMinimumWidth(700)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        title = QLabel("New Project")
        title.setObjectName("heading")
        layout.addWidget(title)
        form = QFormLayout()
        form.setVerticalSpacing(9)
        layout.addLayout(form)
        self.fields = {}
        self.name = QLineEdit()
        self.name.setPlaceholderText("Project name")
        form.addRow("Project name", self.name)
        source = Path(__file__).resolve().parents[2] / "yolov7-improved-ws"
        self.path_field(form, "Save directory", "save_directory", default=str(Path.home() / "Documents"))
        shiprs = source / "data/ShipRSImageNet_V1.1/dataset/ShipRSImageNet"
        self.path_field(form, "Reference dataset", "reference", default=str(shiprs) if shiprs.is_dir() else "")
        test_images = Path(__file__).resolve().parents[1] / "test_images"
        self.path_field(form, "Images to annotate", "images", default=str(test_images) if test_images.is_dir() else "")
        self.path_field(form, "YOLOv7 workspace", "detector_workspace", default=str(source) if source.is_dir() else "")
        checkpoint = source / "best.pt"
        self.path_field(form, "Detector checkpoint", "detector_checkpoint", "PyTorch checkpoints (*.pt *.pth)",
                        str(checkpoint) if checkpoint.is_file() else "")
        self.size = QSpinBox()
        self.size.setRange(128, 2048)
        self.size.setSingleStep(32)
        self.size.setValue(640)
        form.addRow("Detector resolution", self.size)
        sam = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "DinoAnnotator" / "sam_vit_b_01ec64.pth"
        self.path_field(form, "SAM checkpoint", "sam_checkpoint", "PyTorch checkpoints (*.pth *.pt)",
                        str(sam) if sam.is_file() else "")
        self.sam_variant = QComboBox()
        self.sam_variant.addItems(["vit_b", "vit_l", "vit_h"])
        self.fields["sam_checkpoint"].textChanged.connect(self.infer_variant)
        form.addRow("SAM architecture", self.sam_variant)
        self.dino_profile = QComboBox()
        self.dino_profile.addItem("Standard DINOv3 ViT-S/16", "standard")
        self.dino_profile.addItem("Satellite DINOv3 ViT-L/16 (SAT-493M)", "satellite")
        form.addRow("DINOv3 model", self.dino_profile)
        self.path_field(form, "Local DINOv3 folder", "dino_directory")
        self.fields["dino_directory"].setPlaceholderText("Optional · Automatically loads the selected pretrained model")
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0, 100)
        self.margin.setSuffix(" %")
        self.margin.setValue(10)
        form.addRow("DINOv3 crop margin per side", self.margin)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Create Project")
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def path_field(self, form, label, key, file_filter=None, default=""):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(default)
        browse = QPushButton("Browse…")
        layout.addWidget(edit, 1)
        layout.addWidget(browse)
        form.addRow(label, row)
        self.fields[key] = edit

        def choose():
            if file_filter:
                selected, _ = QFileDialog.getOpenFileName(self, label, edit.text(), file_filter)
            else:
                selected = QFileDialog.getExistingDirectory(self, label, edit.text())
            if selected:
                edit.setText(selected)

        browse.clicked.connect(choose)

    def infer_variant(self, filename):
        for variant in ("vit_b", "vit_l", "vit_h"):
            if variant in Path(filename).name.lower():
                self.sam_variant.setCurrentText(variant)
                break

    def validate(self):
        name = self.name.text().strip()
        paths = {key: edit.text().strip() for key, edit in self.fields.items()}
        try:
            if not name or name in (".", "..") or any(c in name for c in '\\/:*?"<>|') or name.endswith("."):
                raise ValueError("Enter a valid project folder name.")
            for key, value in paths.items():
                if key == "dino_directory" and not value:
                    continue
                path = Path(value).expanduser()
                is_file = key.endswith("_checkpoint")
                if not value or not (path.is_file() if is_file else path.is_dir()):
                    raise ValueError(f"Select an existing {key.replace('_', ' ')}.")
                paths[key] = str(path.resolve())
            config = Path(paths.pop("save_directory")) / name / "project.json"
            if config.exists():
                raise ValueError(f"A project already exists at {config}.")
            if not (Path(paths["detector_workspace"]) / "utils/slicing.py").is_file():
                raise ValueError("The YOLOv7 workspace must include utils/slicing.py.")
            self.project = Project(config, dict(paths, version=1, name=name, detector_size=self.size.value(),
                                                sam_variant=self.sam_variant.currentText(), margin=self.margin.value()/100,
                                                dino_profile=self.dino_profile.currentData()))
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Check Project Settings", str(error))
            return
        self.accept()
