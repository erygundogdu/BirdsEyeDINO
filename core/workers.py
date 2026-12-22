import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PySide6.QtCore import QObject, QRunnable, Signal

from core.dataset import discover, read_image
from core.detector import Detector
from core.feature_bank import FeatureBank, KNNIndex
from core.feature_extractor import FeatureExtractor, crop_instance
from core.project import Instance, atomic_write, clip_box, from_yolo, write_json
from core.segmenter import Segmenter


class Signals(QObject):
    result = Signal(object)
    error = Signal(str)
    progress = Signal(str, int, int)


class Job(QRunnable):
    def __init__(self, operation):
        super().__init__()
        self.signals = Signals()
        self.operation = operation

    def run(self):
        try:
            value = self.operation(self.signals.progress.emit)
        except Exception as error:
            self.signals.error.emit(f"{type(error).__name__}: {error}")
        else:
            self.signals.result.emit(value)


class Engine:
    def __init__(self, project):
        self.project = project
        self.settings = project.settings
        self.device = torch.device("cuda" if not self.settings.get("cpu_only") and torch.cuda.is_available() else "cpu")
        self.extractor = self.detector = self.segmenter = None
        self.features = OrderedDict()
        self.masks = OrderedDict()
        self.mask_bytes = 0
        self.bank = None
        self.knn = None
        self.clip_scores = None
        self.multi_encoder = None
        self.multi_details = {}

    def encoder(self):
        if self.extractor is None:
            self.extractor = FeatureExtractor(self.device, self.settings["dino_directory"],
                                              self.settings.get("dino_profile", "satellite"))
        return self.extractor

    def prepare(self, progress, cancelled):
        progress("Scanning annotation images", 0, 0)
        keys = self.project.index_images()
        if not keys:
            raise ValueError(f"No annotation images found in {self.settings['images']}.")
        if self.project.config_path.is_file():
            progress("Loading saved feature bank", 0, 0)
            self.bank = FeatureBank.load(self.project.bank_path)
            if [str(i) for i in self.bank.ids] != sorted(self.settings["classes"], key=int):
                raise ValueError("Saved class mappings and feature bank disagree.")
            if self.settings.get("review_source"):
                if self.settings.get("learn_manifest"):
                    manifest = self.project.root / self.settings["learn_manifest"]
                    self.training_keys = set(manifest.read_text().splitlines())
                    # A saved snapshot may itself consist entirely of reviewed
                    # images. Only independent reference rows stay in the base.
                    mask_path = self.settings.get("reference_mask")
                    mask = (np.load(self.project.root / mask_path, allow_pickle=False)
                            if mask_path else np.zeros(len(self.bank.labels), dtype=bool))
                    base = FeatureBank.build(self.bank.features[mask], self.bank.labels[mask], self.bank.ids)
                    self.knn = KNNIndex(base, self.device)
                    saved = self.project.saved_keys
                    for n, key in enumerate(saved):
                        if cancelled.is_set():
                            return None
                        if key in self.training_keys:
                            progress("Restoring training examples", n, len(saved))
                            self.restore_accepted(key)
                    live = self.knn.labels[:self.knn.size] >= 0
                    extra = self.knn.features[:self.knn.size][live].cpu().numpy()
                    labels = self.knn.labels[:self.knn.size][live].cpu().numpy()
                    self.bank = FeatureBank.build(np.concatenate((base.features, extra)),
                                                  np.concatenate((base.labels, labels)), self.bank.ids)
                    return keys, self.project.completed
                self.knn = KNNIndex(self.bank, self.device)
                owners = json.loads((self.project.root / self.settings["feature_owners"]).read_text())
                for i, key in enumerate(owners):
                    self.knn.excluded.setdefault(key, []).append(i)
                return keys, self.project.completed
            annotated = {key for key in keys if self.project.label_path(key).is_file()}
            self.knn = KNNIndex(self.bank, self.device)
            progress("Loading accepted examples", 0, len(annotated))
            for key in keys:
                if cancelled.is_set():
                    return None
                if key in annotated:
                    self.restore_accepted(key)
            return keys, annotated

        progress("Discovering reference annotations", 0, 0)
        names, grouped = discover(self.settings["reference"])
        total = sum(map(len, grouped.values()))
        if not total:
            raise ValueError("The reference dataset has no labeled instances.")
        if cancelled.is_set():
            return None
        progress("Loading DINOv3", 0, total)
        encoder = self.encoder()
        features = np.empty((total, encoder.dimension), dtype=np.float32)
        labels = np.empty(total, dtype=np.int64)
        crops, classes, done = [], [], 0

        def flush():
            nonlocal done
            features[done:done+len(crops)] = encoder.encode_batch(crops)
            labels[done:done+len(crops)] = classes
            done += len(crops)
            crops.clear()
            classes.clear()
            progress("Extracting instance embeddings", done, total)

        for path, rows in grouped.items():
            if cancelled.is_set():
                return None
            image = read_image(path)
            h, w = image.shape[:2]
            for idx, raw, normalized in rows:
                box = from_yolo(raw, w, h) if normalized else clip_box(raw, w, h)
                if box is None:
                    raise ValueError(f"Invalid reference box {raw} in {path}.")
                if idx not in names:
                    raise ValueError(f"Unknown class {idx} in {path}.")
                crops.append(encoder.preprocess(crop_instance(image, box, self.settings["margin"])))
                classes.append(idx)
                if len(crops) == encoder.batch_size:
                    flush()
        if crops:
            flush()
        if cancelled.is_set():
            return None
        progress("Saving feature bank and class mappings", done, total)
        self.bank = FeatureBank.build(features, labels, names)
        self.knn = KNNIndex(self.bank, self.device)
        self.bank.save(self.project.bank_path)
        self.project.save({str(k): v for k, v in names.items()})
        return keys, set()

    def open_image(self, key):
        if self.segmenter is not None:
            self.segmenter.activate(key)
        image = read_image(Path(self.settings["images"]) / key)
        h, w = image.shape[:2]
        if self.settings.get("margin_vectors"):
            path = self.project.root / self.settings["margin_vectors"] / Path(key).with_suffix(".npz")
            if path.is_file():
                with np.load(path, allow_pickle=False) as cache:
                    for box, vector in zip(cache["boxes"], cache["features"]):
                        item = (key, tuple(box))
                        self.features[item] = vector
                        self.features.move_to_end(item)
                        if len(self.features) > 8192:
                            self.features.popitem(last=False)
        return image, self.project.load_labels(key, w, h)

    def multiscale_predict(self, key, image, rows):
        from core.multiscale import MultiClip, decisions, load_scores, views
        boxes = [row.box for row in rows if row.class_id is None]
        if not boxes:
            return {}, {}
        if self.clip_scores is None:
            self.clip_scores = load_scores(self.project.root)
        cache = self.clip_scores.setdefault(key, {})
        missing = [b for b in boxes if b not in cache]
        if missing:
            if self.multi_encoder is None:
                self.multi_encoder = MultiClip(self.settings["clip_checkpoint"])
            for i in range(0, len(missing), 8):
                batch = missing[i:i+8]
                crops = [view for b in batch for view in views(image, b)]
                cache.update(zip(batch, self.multi_encoder.encode(crops).reshape(-1, 3, 3)))
        vectors = self.encode_boxes(key, image, boxes)
        scores = np.stack([cache[b] for b in boxes])
        return decisions(self.knn, key, boxes, vectors, scores,
                         civil_split=key.startswith("YOLODIOR-R/"))

    def open_review_image(self, key):
        image, rows = self.open_image(key)
        if self.settings.get("multiscale"):
            drafts, self.multi_details = self.multiscale_predict(key, image, rows)
            self.project.proposals[key] = drafts
            h, w = image.shape[:2]
            self.project.export_proposals(key, rows, w, h)
        return image, rows

    def detect(self, key, image):
        size, checkpoint = self.settings["detector_size"], self.settings["detector_checkpoint"]
        cache = self.project.detection_path(key, size, checkpoint)
        if cache.is_file():
            boxes = json.loads(cache.read_text(encoding="utf-8"))
        else:
            if self.detector is None:
                self.detector = Detector(self.settings["detector_workspace"], checkpoint, size, self.device)
            boxes = self.detector.predict(image)[:, :4].tolist()
            # Cross-class duplicate rectangles do not convey a distinct unlabeled proposal.
            boxes = list(dict.fromkeys(tuple(box) for box in boxes))
            write_json(cache, boxes)
        return [Instance(tuple(box)) for box in boxes]

    def embed(self, key, image, boxes):
        pending = list(dict.fromkeys(box for box in boxes if (key, box) not in self.features))
        if pending:
            encoder = self.encoder()
            for start in range(0, len(pending), encoder.batch_size):
                batch = pending[start:start+encoder.batch_size]
                crops = [crop_instance(image, box, self.settings["margin"]) for box in batch]
                for box, feature in zip(batch, encoder.encode(crops)):
                    self.features[key, box] = feature
                    if len(self.features) > 8192:
                        self.features.popitem(last=False)

    def encode_boxes(self, key, image, boxes):
        vectors = []
        for start in range(0, len(boxes), 256):
            batch = boxes[start:start + 256]
            self.embed(key, image, batch)
            vectors.extend(self.features[key, box] for box in batch)
        return np.asarray(vectors, dtype=np.float32).reshape(-1, self.bank.features.shape[1])

    def suggest(self, key, image, box):
        return self.knn.vote(self.encode_boxes(key, image, [box]), key,
                             margin_threshold=self.settings.get("civil_margin"))[0]

    def restore_accepted(self, key):
        content = self.project.label_path(key).read_bytes()
        if not content:
            return
        digest = hashlib.sha256(content).hexdigest()
        path = self.project.accepted_path(key)
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if saved["label_digest"].item() == digest:
                    vectors = saved["features"]
                    self.knn.replace(key, vectors, saved["labels"])
                    if self.settings.get("learn_manifest"):
                        state = json.loads(self.project.progress_path(key).read_text())
                        boxes = [tuple(b) for b, c in state["boxes"] if c is not None]
                        for box, vector in zip(boxes, vectors):
                            self.features[key, box] = vector
                            if len(self.features) > 8192:
                                self.features.popitem(last=False)
                    return
        image, instances = self.open_image(key)
        self.learn(key, image, [i for i in instances if i.class_id is not None], content)

    def learn(self, key, image, instances, content, vectors=None):
        labels = np.asarray([instance.class_id for instance in instances], dtype=np.int64)
        if vectors is None:
            vectors = self.encode_boxes(key, image, [instance.box for instance in instances])
        if self.project.label_path(key).read_bytes() != content:
            return
        path = self.project.accepted_path(key)
        if len(labels):
            digest = hashlib.sha256(content).hexdigest()
            atomic_write(path, lambda stream: np.savez(stream, features=vectors, labels=labels, label_digest=digest))
        else:
            path.unlink(missing_ok=True)
        self.knn.replace(key, vectors, labels)

    def segment(self, key, image, point=None, box=None):
        cache_key = (key, box, point)
        if cache_key not in self.masks:
            if self.segmenter is None:
                self.segmenter = Segmenter(self.settings["sam_checkpoint"], self.settings["sam_variant"], self.device)
            self.remember_mask(cache_key, self.segmenter.predict(key, image, point=point, box=box))
        self.masks.move_to_end(cache_key)
        result = self.masks[cache_key]
        if box is None:
            self.remember_mask((key, result[0], None), result)
        return result

    def remember_mask(self, key, value):
        if key in self.masks:
            return
        self.masks[key] = value
        self.mask_bytes += value[1][2].nbytes
        while len(self.masks) > 1 and (self.mask_bytes > 64 * 1024**2 or len(self.masks) > 512):
            _, removed = self.masks.popitem(last=False)
            self.mask_bytes -= removed[1][2].nbytes
