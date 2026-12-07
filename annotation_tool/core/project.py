import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            with temp:
                write(temp)
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda stream: stream.write(json.dumps(value, indent=2).encode("utf-8")))


def clip_box(box, width, height):
    if not all(math.isfinite(v) for v in box):
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    clipped = (max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2))
    return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else None


def from_yolo(values, width, height):
    x, y, w, h = values
    return clip_box(((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height), width, height)


@dataclass(eq=False)
class Instance:
    box: tuple
    class_id: int = None


@dataclass
class Project:
    config_path: Path
    settings: dict

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        text = path.read_text(encoding="utf-8-sig")
        try:
            settings = yaml.safe_load(text) if path.suffix.lower() in {".yaml", ".yml"} else json.loads(text)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid project YAML: {path}") from error
        if not isinstance(settings, dict) or settings.get("version") != 1 or "classes" not in settings:
            raise ValueError("Unsupported project format.")
        return cls(path, settings)

    @property
    def root(self):
        return self.config_path.parent

    @property
    def bank_path(self):
        return self.root / "feature_bank.npz"

    def save(self, classes):
        self.settings["classes"] = classes
        if self.config_path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_dump(self.settings, sort_keys=False).encode("utf-8")
            atomic_write(self.config_path, lambda stream: stream.write(data))
        else:
            write_json(self.config_path, self.settings)

    def image_key(self, path):
        return Path(path).relative_to(self.settings["images"]).as_posix()

    def label_path(self, key):
        relative = Path(key)
        path = self.root / "labels" / relative.with_suffix(".txt")
        duplicate = self.label_conflicts.get(key)
        return path if not duplicate else path.with_name(relative.name + ".txt")

    def accepted_path(self, key):
        return self.root / "accepted_features" / self.label_path(key).relative_to(self.root / "labels").with_suffix(".npz")

    def index_images(self):
        manifest = self.settings.get("image_manifest")
        keys = ((self.root / manifest).read_text(encoding="utf-8").splitlines() if manifest else
                [self.image_key(p) for p in images(self.settings["images"])])
        counts = {}
        for key in keys:
            stem = str(Path(key).with_suffix("")).casefold()
            counts[stem] = counts.get(stem, 0) + 1
        self.label_conflicts = {key: counts[str(Path(key).with_suffix("")).casefold()] > 1 for key in keys}
        return keys

    def load_labels(self, key, width, height):
        path = self.label_path(key)
        if not path.exists():
            return None
        result = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, *coordinates = line.split()
            box = from_yolo(tuple(map(float, coordinates)), width, height)
            if box is None or str(int(class_id)) not in self.settings["classes"]:
                raise ValueError(f"Invalid annotation in {path}: {line}")
            result.append(Instance(box, int(class_id)))
        return result

    def save_labels(self, key, instances, width, height):
        lines = []
        for instance in instances:
            if instance.class_id is None:
                continue
            x1, y1, x2, y2 = instance.box
            values = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
            lines.append(f"{instance.class_id} " + " ".join(f"{v:.10f}" for v in values) + "\n")
        content = "".join(lines).encode("ascii")
        path = self.label_path(key)
        if path.is_file() and path.read_bytes() == content:
            return content
        for manifest in self.settings.get("yolo_manifests", []):
            # This YOLOv7 fork reuses an existing label cache without checking its inputs.
            (self.root / manifest).with_suffix(".cache").unlink(missing_ok=True)
        atomic_write(path, lambda stream: stream.write(content))
        return content

    def detection_path(self, key, size, checkpoint):
        source = (Path(self.settings["images"]) / key).stat()
        model = Path(checkpoint).stat()
        identity = (key, source.st_size, source.st_mtime_ns, size, checkpoint, model.st_mtime_ns, model.st_size)
        return self.root / ".detections" / (hashlib.sha256(repr(identity).encode()).hexdigest() + ".json")
