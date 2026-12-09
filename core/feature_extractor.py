import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

SATELLITE_MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"
STANDARD_MODEL = "timm/vit_small_patch16_dinov3.lvd1689m"
MEAN = (0.430, 0.411, 0.296)
STD = (0.213, 0.156, 0.143)


def crop_instance(image, box, margin=0.0):
    x1, y1, x2, y2 = box
    dx, dy = (x2-x1)*margin, (y2-y1)*margin
    return image[max(0, math.floor(y1-dy)):math.ceil(y2+dy),
                 max(0, math.floor(x1-dx)):math.ceil(x2+dx)]


class FeatureExtractor:
    size = 224
    batch_size = 8

    def __init__(self, device, source="", profile="satellite"):
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.profile = profile
        if source and not self.has_weights(Path(source)):
            raise FileNotFoundError(f"DINOv3 requires config.json and safetensors in {source}.")
        if profile == "standard":
            from timm import create_model

            cache = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "DinoAnnotator/dinov3-vit-s16-lvd1689m"
            directory = Path(source) if source else cache
            model_id = f"hf-hub:{STANDARD_MODEL}"
            if self.has_weights(directory):
                config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
                if config.get("architecture") != "vit_small_patch16_dinov3":
                    raise ValueError("Select a timm DINOv3 ViT-S/16 checkpoint for the standard profile.")
                model_id = f"local-dir:{directory}"
            self.model = create_model(model_id, pretrained=True, img_size=self.size)
            if self.model.num_features != 384:
                raise ValueError("Expected the standard DINOv3 ViT-S/16 checkpoint.")
            self.dimension = self.model.num_features
            cfg = self.model.pretrained_cfg
            mean, std = cfg["mean"], cfg["std"]
            self.interpolation = "bicubic"
        elif profile == "satellite":
            self.model = self.load_satellite(source, self.dtype)
            self.dimension = self.model.config.hidden_size
            mean, std = MEAN, STD
            self.interpolation = "bilinear"
        else:
            raise ValueError(f"Unknown DINOv3 model profile: {profile}.")
        self.model.to(device=device, dtype=self.dtype).eval().requires_grad_(False)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    @staticmethod
    def has_weights(directory):
        return (directory / "config.json").is_file() and any(path.is_file() for path in directory.glob("*.safetensors"))

    @staticmethod
    def load_satellite(source, dtype):
        from transformers import DINOv3ViTModel

        try:
            model, info = DINOv3ViTModel.from_pretrained(
                source or SATELLITE_MODEL, use_safetensors=True, local_files_only=bool(source),
                torch_dtype=dtype, output_loading_info=True)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot load {source or SATELLITE_MODEL}. Select its local Hugging Face folder "
                               f"or obtain access and run hf auth login.\n{error}") from error
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError("Satellite DINOv3 weights are incomplete or incompatible.")
        config = model.config
        if (config.hidden_size, config.patch_size, config.num_hidden_layers) != (1024, 16, 24):
            raise ValueError("Expected the satellite-pretrained DINOv3 ViT-L/16 checkpoint.")
        return model

    def preprocess(self, crop):
        h, w = crop.shape[:2]
        scale = self.size / max(h, w)
        height, width = max(1, round(h*scale)), max(1, round(w*scale))
        rgb = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(rgb).unsqueeze(0).float().div_(255)
        resized = F.interpolate(tensor, (height, width), mode=self.interpolation,
                                align_corners=False, antialias=True)[0].clamp_(0, 1)
        left, top = (self.size-width)//2, (self.size-height)//2
        padded = F.pad(resized, (left, self.size-width-left, top, self.size-height-top), value=114/255)
        return (padded - self.mean) / self.std

    def encode(self, crops):
        return self.encode_batch([self.preprocess(crop) for crop in crops])

    @torch.inference_mode()
    def encode_batch(self, inputs):
        batch = torch.stack(inputs).to(self.device, self.dtype)
        tokens = (self.model.forward_features(batch) if self.profile == "standard"
                  else self.model(pixel_values=batch).last_hidden_state)
        cls = tokens[:, 0].float()
        if not torch.isfinite(cls).all() or (cls.norm(dim=1) < 1e-8).any():
            raise ValueError("DINOv3 returned an invalid CLS embedding.")
        return F.normalize(cls, dim=1).cpu().numpy()
