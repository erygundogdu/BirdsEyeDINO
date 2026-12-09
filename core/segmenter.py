import math
from collections import OrderedDict

import cv2
import numpy as np
import torch


def local_region(width, height, point=None, box=None):
    if box is None:
        cx, cy = point
        # Quantize point windows so nearby prompts can reuse the image embedding.
        cx = 128 * round(cx / 128)
        cy = 128 * round(cy / 128)
        size = 640
    else:
        x1, y1, x2, y2 = box
        span = max(x2-x1, y2-y1)
        if width <= 1024 and height <= 1024 and span >= 192:
            return 0, 0, width, height
        size = max(320, math.ceil(span * 1.5 / 128) * 128)
        cx, cy = (x1+x2)/2, (y1+y2)/2
    w, h = min(size, width), min(size, height)
    left = min(max(0, int(cx-w/2)), width-w)
    top = min(max(0, int(cy-h/2)), height-h)
    return left, top, left+w, top+h


class Segmenter:
    def __init__(self, checkpoint, variant, device):
        from segment_anything import SamPredictor, sam_model_registry

        model = sam_model_registry[variant]()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.predictor = SamPredictor(model.to(device).eval().requires_grad_(False))
        self.regions = OrderedDict()
        self.active = None

    def activate(self, key):
        if self.active != key:
            self.active = key
            self.regions.clear()
            self.predictor.reset_image()

    @torch.inference_mode()
    def predict(self, key, image, point=None, box=None):
        h, w = image.shape[:2]
        x, y, right, bottom = local_region(w, h, point, box)
        region = (x, y, right, bottom)
        self.activate(key)
        cache_key = region
        predictor = self.predictor
        if cache_key in self.regions:
            predictor.features, predictor.original_size, predictor.input_size = self.regions[cache_key]
            predictor.is_image_set = True
            self.regions.move_to_end(cache_key)
        else:
            predictor.set_image(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2RGB))
            self.regions[cache_key] = (predictor.features, predictor.original_size, predictor.input_size)
            if len(self.regions) > 3:
                self.regions.popitem(last=False)
        prompt = np.asarray([np.subtract(point, (x, y))], dtype=np.float32) if point is not None else None
        local_box = np.subtract(box, (x, y, x, y)).astype(np.float32) if box is not None else None
        masks, scores, _ = predictor.predict(point_coords=prompt, point_labels=None if prompt is None else np.array([1]),
                                             box=local_box, multimask_output=True)
        options = []
        for mask, score in zip(masks, scores):
            if not np.isfinite(score):
                continue
            if prompt is not None:
                px, py = np.floor(prompt[0]).astype(int)
                if not (0 <= py < mask.shape[0] and 0 <= px < mask.shape[1] and mask[py, px]):
                    continue
                count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
                if count <= 1:
                    continue
                component = labels[py, px]
                lx, ly, mw, mh, area = stats[component]
                if area < 4 or (area > .85 * mask.size and len(masks) > 1):
                    continue
                mask = labels == component
            else:
                ys, xs = np.where(mask)
                if xs.size < 4:
                    continue
                lx, ly = xs.min(), ys.min()
                mw, mh = xs.max()-lx+1, ys.max()-ly+1
            tight = (int(lx+x), int(ly+y), int(lx+x+mw), int(ly+y+mh))
            rank = float(score)
            if box is not None:
                intersection = max(0, min(tight[2], box[2])-max(tight[0], box[0])) * max(
                    0, min(tight[3], box[3])-max(tight[1], box[1]))
                if not intersection:
                    continue
                rank += .25 * intersection / (mw*mh + (box[2]-box[0])*(box[3]-box[1]) - intersection)
            options.append((rank, tight, mask))
        if not options:
            raise ValueError("SAM did not produce a valid mask for this prompt.")
        _, tight, mask = max(options, key=lambda row: row[0])
        x1, y1, x2, y2 = tight
        return tight, (x1, y1, mask[y1-y:y2-y, x1-x:x2-x].copy())
