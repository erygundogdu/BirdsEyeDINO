"""Assign ship subtypes to existing boxes and save an editable annotation project."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from threading import Event

import numpy as np
import torch

from core.dataset import discover, read_image
from core.feature_bank import FeatureBank
from core.feature_extractor import crop_instance
from core.project import IMAGE_EXTENSIONS, Instance, Project, from_yolo
from core.workers import Engine


SPLITS = ("train", "val", "test")


def seed_bank(previous, reference):
    """Reuse the same embeddings for boxes whose taxonomy was remapped."""
    old_root = Path(previous.settings["reference"])
    names, groups = discover(old_root, ship_level=2)
    old_bank = FeatureBank.load(previous.bank_path)
    remapped = {}
    source_groups = defaultdict(list)
    new_names = None
    for split in sorted(SPLITS):
        old = json.loads((old_root / "COCO_Format" / f"ShipImageNet_{split}_bnbox_level_2.json").read_text())
        new = json.loads((reference / "COCO_Format" / f"ShipImageNet_{split}_custom.json").read_text())
        classes = {i: row["name"] for i, row in enumerate(sorted(new["categories"], key=lambda row: row["id"]))}
        if new_names is None:
            new_names = classes
        if new_names != classes or old["images"] != new["images"]:
            raise ValueError(f"Unmatched reference categories or images in {split}.")
        new_ids = {row["id"]: i for i, row in enumerate(sorted(new["categories"], key=lambda row: row["id"]))}
        by_id = {row["id"]: row for row in new["annotations"]}
        filenames = {row["id"]: row["file_name"] for row in old["images"]}
        for ann in old["annotations"]:
            fname = filenames[ann["image_id"]]
            x, y, width, height = ann["bbox"]
            source_groups[fname].append((ann["category_id"] - 1, (x, y, x + width, y + height), False))
            changed = by_id.pop(ann["id"], None)
            if changed is not None:
                if changed["image_id"] != ann["image_id"] or changed["bbox"] != ann["bbox"]:
                    raise ValueError(f"Changed reference geometry for {fname}, annotation {ann['id']}.")
                value = new_ids[changed["category_id"]]
            else:
                value = -1
            remapped.setdefault(fname, []).append(value)
        if by_id:
            raise ValueError(f"Extra custom annotations in {split}.")

    if list(source_groups) != [path.name for path in groups]:
        raise ValueError("Source feature image order has changed.")
    labels, original_labels = [], []
    for path, rows in groups.items():
        if rows != source_groups[path.name]:
            raise ValueError(f"Source feature annotation order has changed in {path.name}.")
        labels.extend(remapped[path.name])
        original_labels.extend(row[0] for row in rows)
    if previous.settings["classes"] != {str(i): name for i, name in names.items()} or not np.array_equal(
        original_labels, old_bank.labels
    ):
        raise ValueError("The saved Level 2 feature bank does not match the source labels.")
    labels = np.asarray(labels, dtype=np.int64)
    keep = labels >= 0
    return FeatureBank.build(old_bank.features[keep], labels[keep], new_names), new_names


def ship_boxes(image_root, label_root):
    """Use source labels solely to locate the ship boxes."""
    groups = {}
    for dataset in ("YOLODIOR-R", "BARTIN_GEMI_SPLIT"):
        for split in SPLITS:
            src = label_root / dataset / split / "labels"
            prefix = Path(dataset) / split
            # The local DIOR train/val labels use three classes. Test retains all 20.
            ship_class = (13 if split == "test" else 1) if dataset == "YOLODIOR-R" else 0
            files = {p.stem: p for p in (image_root / prefix).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
            for path in sorted(src.glob("*.txt")):
                boxes = []
                for line in path.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    cls, *values = line.split()
                    if int(cls) == ship_class:
                        if len(values) != 4:
                            raise ValueError(f"Expected normalized horizontal boxes in {path}.")
                        boxes.append(tuple(map(float, values)))
                if boxes:
                    try:
                        image = files[path.stem]
                    except KeyError as error:
                        raise FileNotFoundError(f"Missing image for {path}.") from error
                    groups[(prefix / image.name).as_posix()] = boxes
    return groups


def run(args):
    torch.set_num_threads(2)
    previous = Project.load(args.level2_project)
    image_root = args.output.resolve().parent / "images"
    groups = ship_boxes(image_root, args.source_data)
    keys = sorted(groups)
    if args.output.exists():
        project = Project.load(args.output)
        if project.index_images() != keys:
            raise ValueError("The image manifest no longer matches the source dataset.")
    else:
        settings = dict(previous.settings, reference=str(args.reference.resolve()), images=str(image_root),
                        name="YOLODIOR-R and BARTIN ship review", image_manifest="images.txt")
        project = Project(args.output.resolve(), settings)
        bank, names = seed_bank(previous, args.reference.resolve())
        (project.root / "images.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
        bank.save(project.bank_path)
        project.save({str(i): name for i, name in names.items()})

    engine = Engine(project)
    keys, completed = engine.prepare(lambda *_: None, Event())
    order = list(keys)
    random.Random(2026).shuffle(order)
    pending = [key for key in order if key not in completed]
    print(f"{len(keys)} ship scenes, {len(completed)} already labeled, {len(pending)} pending.", flush=True)
    if not pending:
        return
    encoder = engine.encoder()
    margin = project.settings["margin"]
    tallies = Counter()
    for start in range(0, len(pending), 16):
        prepared, inputs = [], []
        for key in pending[start:start + 16]:
            image = read_image(image_root / key)
            height, width = image.shape[:2]
            boxes = list(dict.fromkeys(box for box in (
                from_yolo(raw, width, height) for raw in groups[key]
            ) if box is not None))
            tallies["invalid or duplicate boxes"] += len(groups[key]) - len(boxes)
            prepared.append((key, height, width, boxes))
            inputs.extend(encoder.preprocess(crop_instance(image, box, margin)) for box in boxes)

        batches = [encoder.encode_batch(inputs[i:i+32]) for i in range(0, len(inputs), 32)]
        vectors = np.concatenate(batches) if batches else np.empty((0, encoder.dimension), dtype=np.float32)
        offset = 0
        for key, height, width, boxes in prepared:
            features = vectors[offset:offset + len(boxes)]
            offset += len(boxes)
            votes = engine.knn.vote(features, key)
            rows = [Instance(box, label) for box, (label, _) in zip(boxes, votes)]
            # Commit accepted examples together after voting on the whole image.
            content = project.save_labels(key, rows, width, height)
            engine.learn(key, None, rows, content, vectors=features)
            tallies["labeled boxes"] += len(rows)
        if start % 256 == 0 or start + 16 >= len(pending):
            print(f"{min(start + 16, len(pending))}/{len(pending)} new scenes, {dict(tallies)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--level2-project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
