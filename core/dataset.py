import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from core.project import images


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def discover(root, ship_level=3):
    """Return class names and image-grouped instances; YOLO boxes stay normalized."""
    root = Path(root)
    paths = images(root)
    if not paths:
        raise ValueError(f"No reference images found in {root}.")
    by_name = defaultdict(list)
    by_stem = defaultdict(list)
    known_paths = set(paths)
    for path in paths:
        by_name[path.name.casefold()].append(path)
        by_stem[path.stem.casefold()].append(path)

    def resolve(filename):
        relative = Path(filename.replace("\\", "/"))
        exact = root / relative
        if exact in known_paths:
            return exact
        matches = by_name[relative.name.casefold()]
        if not matches:
            matches = by_stem[relative.stem.casefold()]
        if len(matches) != 1:
            raise ValueError(f"Expected one reference image for {filename!r}, found {len(matches)}.")
        return matches[0]

    coco = []
    for path in sorted(root.rglob("*.json")):
        with path.open(encoding="utf-8-sig") as stream:
            try:
                data = json.load(stream)
            except (ValueError, UnicodeError):
                continue
        if isinstance(data, dict) and {"images", "annotations", "categories"} <= data.keys():
            coco.append((path, data))
    grouped = defaultdict(list)
    if coco:
        ship = [(path, data) for path, data in coco
                if re.search(rf"bnbox_level[_-]?{ship_level}\b", path.stem, re.I)]
        coco = ship or coco
        names, seen = {}, set()
        for path, data in coco:
            for row in data["categories"]:
                idx, name = int(row["id"]), str(row["name"])
                if idx in names and names[idx] != name:
                    raise ValueError(f"Conflicting COCO categories in {path}. Select one annotation hierarchy.")
                names[idx] = name
            filenames = {row["id"]: row["file_name"] for row in data["images"]}
            source_images = {}
            for row in data["annotations"]:
                if len(row["bbox"]) != 4:
                    raise ValueError(f"Expected horizontal COCO boxes in {path}.")
                image_id = row["image_id"]
                if image_id not in source_images:
                    source_images[image_id] = resolve(filenames[image_id])
                source = source_images[image_id]
                x, y, w, h = row["bbox"]
                idx = int(row["category_id"])
                box = (x, y, x+w, y+h)
                key = (source, idx, row.get("id", tuple(box)), box)
                if key not in seen:
                    grouped[source].append((idx, box, False))
                    seen.add(key)
        # COCO taxonomy IDs can be sparse or one-based. Export contiguous YOLO IDs.
        mapping = {old: new for new, old in enumerate(sorted(names))}
        return ({mapping[k]: v for k, v in names.items()},
                {p: [(mapping[c], b, n) for c, b, n in rows] for p, rows in grouped.items()})

    for path in sorted(root.rglob("*.xml")):
        if any("oriented" in part.lower() for part in path.parts):
            continue
        tree = ET.parse(path).getroot()
        for obj in tree.findall("object"):
            node = obj.find("bndbox")
            if node is None:
                continue
            name = obj.findtext("name")
            x1, y1, x2, y2 = (float(node.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            grouped[resolve(path.stem)].append((name, (x1-1, y1-1, x2, y2), False))
    if grouped:
        names = sorted({row[0] for rows in grouped.values() for row in rows})
        ids = {name: i for i, name in enumerate(names)}
        return dict(enumerate(names)), {p: [(ids[c], b, n) for c, b, n in rows] for p, rows in grouped.items()}

    names = {}
    for path in sorted([*root.glob("*.yaml"), *root.glob("*.yml")]):
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and data.get("names"):
            raw = data["names"]
            names = dict(enumerate(raw)) if isinstance(raw, list) else {int(k): str(v) for k, v in raw.items()}
            break
    if not names and (root / "classes.txt").exists():
        names = dict(enumerate((root / "classes.txt").read_text(encoding="utf-8-sig").splitlines()))
    for path in paths:
        label = path.with_suffix(".txt")
        parts = path.relative_to(root).parts
        if "images" in parts[:-1]:
            parts = list(parts)
            parts[parts.index("images")] = "labels"
            candidate = (root / Path(*parts)).with_suffix(".txt")
            if candidate.is_file():
                label = candidate
        if label.is_file():
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                cls, *box = line.split()
                if len(box) != 4 or int(cls) < 0:
                    raise ValueError(f"Expected YOLO detection labels in {label}.")
                idx = int(cls)
                names.setdefault(idx, f"Class {idx}")
                grouped[path].append((idx, tuple(map(float, box)), True))
    if not grouped:
        raise ValueError(f"No COCO, VOC or YOLO detection annotations found in {root}.")
    return names, grouped
