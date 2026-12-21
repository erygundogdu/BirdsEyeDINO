"""Offline ship proposals. Only explicitly confirmed annotations enter the GUI KNN."""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from core.project import Instance

PREFIXES = ("a satellite image of ", "an aerial photograph of ", "a top down view of ")
PROMPTS = (
    ("a naval warship", "a military navy destroyer or frigate", "a submarine",
     "a military aircraft carrier", "a grey naval patrol ship"),
    ("a civilian yacht", "a small speedboat", "a fishing boat", "a passenger ferry",
     "a tugboat", "a sailboat in a marina", "a small recreational boat"),
    ("a container cargo ship", "a bulk carrier with cargo hatches", "an oil tanker ship",
     "a freight barge", "a roll on roll off cargo ship", "a long commercial cargo vessel"),
)


def clip_crop(image, box):
    x, y, X, Y = box
    radius = max(X-x, Y-y) * 0.63
    cx, cy = (x+X)/2, (y+Y)/2
    crop = image[max(0, int(cy-radius)):int(cy+radius+1), max(0, int(cx-radius)):int(cx+radius+1)]
    method = cv2.INTER_CUBIC if radius < 112 else cv2.INTER_AREA
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (224, 224), interpolation=method)


def unit(value):
    return torch.nn.functional.normalize(getattr(value, "pooler_output", value).float(), dim=-1)


class ShipCLIP:
    @torch.inference_mode()
    def __init__(self, checkpoint, device):
        from transformers import CLIPModel, CLIPTokenizer

        self.device = torch.device(device)
        model = CLIPModel.from_pretrained(checkpoint).eval()
        tokenizer = CLIPTokenizer.from_pretrained(checkpoint)
        self.text = []
        for names in PROMPTS:
            texts = [prefix + name for prefix in PREFIXES for name in names]
            tokens = tokenizer(texts, padding=True, return_tensors="pt")
            self.text.append(unit(model.get_text_features(**tokens)).numpy())
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.vision = model.vision_model.to(self.device, self.dtype)
        self.projection = model.visual_projection.to(self.device, self.dtype)

    @torch.inference_mode()
    def encode(self, image, boxes):
        crops = np.stack([clip_crop(image, b) for b in boxes])
        x = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255
        mean = torch.tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        std = torch.tensor([.26862954, .26130258, .27577711])[None, :, None, None]
        x = ((x-mean)/std).to(self.device, self.dtype)
        pooled = self.vision(pixel_values=x).pooler_output
        return unit(self.projection(pooled)).cpu().numpy()

    def language_scores(self, vectors):
        return np.stack([(vectors @ group.T).reshape(len(vectors), len(PREFIXES), -1).mean(1).max(1)
                         for group in self.text], axis=1)


def ensemble(dino, clip, language, targets, training, sizes, anchors):
    """Use the three-class DIOR weighting recipe. Scores are uncalibrated."""
    fit_rows = training & (targets >= 0)
    if set(targets[fit_rows]) != {0, 1, 2}:
        raise ValueError("Confirm examples of all three classes in the training split before running CLIP.")
    weights = np.ones(len(targets))
    weights[targets == 0] = np.where(sizes[targets == 0] < 150, .04, .45)
    weights[(targets == 2) & (sizes < 120)] = 2.
    weights[anchors & (targets == 1)] = 1.3

    def fit(features):
        centered = normalize(features - features[training].mean(0))
        model = LogisticRegression(C=3, max_iter=300)
        model.fit(centered[fit_rows], targets[fit_rows], sample_weight=weights[fit_rows])
        return model.decision_function(centered)

    lang = np.clip((language - language.mean(1, keepdims=True))*18, -1.1, 1.1)
    return softmax(.55*fit(dino) + .55*fit(clip) + .45*lang, axis=1)


def proposals(project, engine, stream, clip, anchors_path=None):
    anchors = {}
    if anchors_path:
        with Path(anchors_path).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                anchors[(r["image"], int(r["row"]))] = int(r["class_id"])
    records, features, visual, targets, training, sizes, seeded = [], [], [], [], [], [], []
    for key, image, instances, vectors in stream:
        records.append((key, image.shape[:2], instances))
        features.append(vectors)
        for start in range(0, len(instances), 16):
            visual.append(clip.encode(image, [r.box for r in instances[start:start+16]]))
        for j, row in enumerate(instances):
            seed = anchors.pop((key, j), None)
            if seed is not None and (row.class_id is not None or key not in engine.training_keys or seed not in (0, 1, 2)):
                raise ValueError(f"Invalid anchor for {key} box {j}")
            seeded.append(seed is not None)
            targets.append(seed if seed is not None else (-1 if row.class_id is None else row.class_id))
            training.append(key in engine.training_keys)
            x, y, X, Y = row.box
            sizes.append(max(X-x, Y-y))
    if anchors or not visual:
        raise ValueError("Unknown anchors or no ship boxes.")
    v = np.concatenate(visual)
    language = clip.language_scores(v)
    scores = ensemble(np.concatenate(features), v, language, np.array(targets),
                      np.array(training), np.array(sizes), np.array(seeded))
    snapshot = {}
    project.settings["proposal_export"] = "YOLO/labels"
    with (project.root / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "row", "x1", "y1", "x2", "y2", "final_class", "source", "priority",
                         "clip_military", "clip_civil", "clip_cargo", "military", "civil", "cargo"])
        i = 0
        for key, (h, w), instances in records:
            snapshot[key] = []
            draft = []
            for j, row in enumerate(instances):
                label = targets[i] if targets[i] >= 0 else scores[i].argmax()
                flag = bool(targets[i] < 0 and scores[i].max() < .75)
                origin = "confirmed" if row.class_id is not None else "anchor" if seeded[i] else "CLIP+DINO"
                if row.class_id is None:
                    snapshot[key].append([row.box, int(label), flag, bool(sizes[i] <= 64.000001)])
                writer.writerow([key, j, *row.box, label, origin, int(flag), *language[i], *scores[i]])
                draft.append(Instance(row.box, int(label)))
                i += 1
            project.export_proposals(key, draft, w, h)
    return snapshot
