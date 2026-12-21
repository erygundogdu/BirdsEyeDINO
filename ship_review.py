"""Prepare a separate three-class review from a saved reference project and YOLO boxes."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from threading import Event

import numpy as np

from core.feature_bank import FeatureBank
from core.project import Project, images, write_json, atomic_write
from core.workers import Engine


CLASSES = {"0": "Military", "1": "Civil", "2": "Cargo"}


def prepare_copy(source, output, labels=None, training=None):
    """Copy confirmed inputs only. Never promote old predictions to training labels."""
    if source.settings["classes"] != CLASSES:
        raise ValueError(f"Expected classes {CLASSES}")
    settings = dict(source.settings)
    for field in ("margin_snapshot", "proposal_export", "yolo_manifests", "feature_owners"):
        settings.pop(field, None)
    settings.update(name=output.name, cpu_only=True, image_manifest="images.txt",
                    learn_manifest="training.txt", review_source="source.json",
                    civil_margin=0.05, margin_vectors="vectors", reference_mask="reference_mask.npy")
    dest = Project(output.resolve() / "review.yaml", settings)
    bank = FeatureBank.load(source.bank_path)
    mask = np.ones(len(bank.labels), dtype=bool)
    if source.settings.get("reference_mask"):
        mask = np.load(source.root / source.settings["reference_mask"], allow_pickle=False)
    elif source.settings.get("learn_manifest"):
        # Some projects keep an analysis snapshot of the accepted rows as their bank.
        mask[:] = False
    if mask.dtype != bool or mask.shape != bank.labels.shape:
        raise ValueError("Reference mask does not match the bank.")
    if source.settings.get("feature_owners"):
        raise ValueError("Use an independent reference bank or a training-manifest project.")
    if labels is not None:
        if training is None:
            raise ValueError("Pass --training with --labels.")
        image_root = Path(settings["images"])
        keys = [path.relative_to(image_root).as_posix() for path in images(image_root)]
        if len({str(Path(k).with_suffix("")).casefold() for k in keys}) != len(keys):
            raise ValueError("Duplicate image stems cannot share a YOLO label file.")
        raw = {}
        for key in keys:
            text = (labels / Path(key).with_suffix(".txt")).read_text(encoding="utf-8-sig")
            for row in text.splitlines():
                if not row.strip():
                    continue
                c, *xywh = row.split()
                if c not in ("0", "1", "2") or len(xywh) != 4 or not np.isfinite(list(map(float, xywh))).all():
                    raise ValueError(f"Invalid input for {key}: {row}")
            raw[key] = text
    else:
        if not source.settings.get("review_source") or not source.settings.get("learn_manifest"):
            raise ValueError("For initial import pass --labels and --training.")
        keys = source.index_images()
        raw = source.source
        training = training or source.root / source.settings["learn_manifest"]
    train = set(training.read_text(encoding="utf-8-sig").splitlines())
    if not keys or not train or not train.issubset(keys):
        raise ValueError("Training manifest must contain relative image keys from the project.")
    dest.root.mkdir(parents=True, exist_ok=False)
    bank.save(dest.bank_path)
    np.save(dest.root / "reference_mask.npy", mask)
    (dest.root / "images.txt").write_text("\n".join(keys), encoding="utf-8")
    (dest.root / "training.txt").write_text("\n".join(sorted(train)), encoding="utf-8")
    write_json(dest.root / "source.json", raw)
    if labels is None:
        for key in keys:
            state = source.progress_path(key)
            if not state.exists():
                continue
            data = json.loads(state.read_text(encoding="utf-8"))
            data.pop("drafts", None)
            write_json(dest.progress_path(key), data)
            for path in (source.label_path(key), source.accepted_path(key)):
                if path.exists():
                    target = dest.root / path.relative_to(source.root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
    dest.save(CLASSES)
    return dest


def batches(project, engine, keys, old_cache):
    for n, key in enumerate(keys):
        image, instances = engine.open_image(key)
        boxes = [row.box for row in instances]
        if None in boxes or len(set(boxes)) != len(boxes):
            raise ValueError(f"Invalid or duplicate boxes in {key}")
        if old_cache:
            file = old_cache / Path(key).with_suffix(".npz")
            if file.exists():
                with np.load(file, allow_pickle=False) as data:
                    engine.features.update({(key, tuple(b)): v for b, v in zip(data["boxes"], data["features"])})
        vectors = engine.encode_boxes(key, image, boxes)
        path = project.root / "vectors" / Path(key).with_suffix(".npz")
        atomic_write(path, lambda f: np.savez(f, boxes=np.array(boxes).reshape(-1, 4), features=vectors))
        if n % 100 == 0:
            print(f"{n}/{len(keys)} images", flush=True)
        yield key, image, instances, vectors
        engine.features.clear()


def margins(project, engine, stream):
    snapshot = {}
    with (project.root / "margin-review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "row", "x1", "y1", "x2", "y2", "assigned", "prediction",
                         "vote_share", "civil_max", "cargo_max", "civil_minus_cargo", "flag", "small"])
        for key, _, rows, vectors in stream:
            snapshot[key] = []
            for start in range(0, len(rows), 128):
                votes = engine.knn.vote(vectors[start:start+128], key, margin_threshold=project.settings["civil_margin"])
                for i, result in enumerate(votes, start):
                    row = rows[i]
                    x, y, X, Y = row.box
                    small = X-x <= 64.000001 and Y-y <= 64.000001
                    writer.writerow([key, i, *row.box, row.class_id, *result, small])
                    if row.class_id is None:
                        snapshot[key].append([row.box, result[0], result[-1], small])
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path, help="New directory")
    parser.add_argument("--labels", type=Path, help="Import YOLO labels with class 1 pending")
    parser.add_argument("--training", type=Path, help="Training image keys relative to the image directory")
    parser.add_argument("--vlm", action="store_true", help="Generate CLIP + DINO proposals instead of margin flags")
    parser.add_argument("--clip", default="openai/clip-vit-base-patch32", help="Hugging Face CLIP ID or local folder")
    parser.add_argument("--anchors", type=Path, help="Optional CSV of reviewed training examples")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA during batch processing if available")
    args = parser.parse_args()
    if args.anchors and not args.vlm:
        parser.error("--anchors requires --vlm")
    source = Project.load(args.project)
    project = prepare_copy(source, args.output, args.labels, args.training)
    project.settings["cpu_only"] = not args.cuda
    engine = Engine(project)
    keys, _ = engine.prepare(lambda *_: None, Event())
    old_cache = source.settings.get("margin_vectors")
    stream = batches(project, engine, keys, source.root / old_cache if old_cache else None)
    if args.vlm:
        from core.ship_vlm import ShipCLIP, proposals
        snapshot = proposals(project, engine, stream, ShipCLIP(args.clip, engine.device), args.anchors)
    else:
        snapshot = margins(project, engine, stream)
    write_json(project.root / "snapshot.json", snapshot)
    project.settings["margin_snapshot"] = "snapshot.json"
    project.settings["cpu_only"] = True
    project.save(CLASSES)
    print(f"Open {project.config_path}")


if __name__ == "__main__":
    main()
