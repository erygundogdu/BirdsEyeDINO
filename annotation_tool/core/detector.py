import importlib
import sys
from pathlib import Path

import numpy as np
import torch


class Detector:
    def __init__(self, workspace, checkpoint, size, device):
        root = Path(workspace).resolve()
        if not (root / "utils/slicing.py").is_file():
            raise FileNotFoundError(f"YOLOv7 workspace with utils/slicing.py required: {root}")
        for name in ("models", "utils"):
            module = sys.modules.get(name)
            if module is not None and root not in Path(module.__file__).resolve().parents:
                raise RuntimeError(f"{name} is already imported from another workspace. Restart the application.")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        # Prevent Python from writing bytecode into the external workspace.
        sys.dont_write_bytecode = True
        loader = importlib.import_module("models.experimental")
        common = importlib.import_module("models.common")
        self.sliced = importlib.import_module("utils.slicing").sliced_predictions
        self.model = loader.attempt_load(checkpoint, map_location=device)
        for module in self.model.modules():
            if type(module).__name__ == "SAM" and not hasattr(module, "max_kernel"):
                if not all(hasattr(module, key) for key in ("max_like", "avg_w", "conv", "act")):
                    raise RuntimeError("Unsupported historical YOLOv7 attention layer.")
                module.__class__ = common.SpatialAttention1
        self.model.eval().requires_grad_(False)
        self.device = device
        self.half = device.type == "cuda"
        if self.half:
            self.model.half()
        stride = int(self.model.stride.max())
        self.size = ((size + stride - 1) // stride) * stride

    @torch.inference_mode()
    def predict(self, bgr):
        rgb = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)))
        # A small image is one padded native-resolution tile.
        return self.sliced(self.model, rgb, self.size, self.device, self.half, conf=.25, iou=.45).cpu().numpy()
