# DINO Annotator

A PySide6 desktop tool for annotating aerial images. YOLOv7 proposes boxes at native resolution, SAM segments point and box prompts, and DINOv3 suggests fine-grained classes. Confirmed boxes export as standard YOLO detection labels.

## Setup

1. Use Python 3.9 or newer with a compatible PyTorch and torchvision pair. Start with your existing YOLOv7 environment if it already has CUDA support. On this workstation, activate `neuralfinal`, then activate the prepared workspace environment from the project directory. In Anaconda Prompt or Command Prompt, use `call .venv\Scripts\activate.bat`. In PowerShell, use `.\.venv\Scripts\Activate.ps1`. On Windows, `where.exe python` should list the workspace's `.venv\Scripts\python.exe` first.
2. For a fresh installation, run `python -m pip install -r requirements.txt` in the chosen environment.
3. Keep `yolov7-improved-ws` available with its `utils/slicing.py` and a trusted `best.pt`. Select a SAM v1 ViT-B, ViT-L or ViT-H checkpoint and its matching architecture. ViT-B uses the least GPU memory. [Official SAM checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints)
4. **Standard DINOv3 ViT-S/16** is the default. Leave **Local DINOv3 folder** blank to use the installed weights or download the public checkpoint automatically. [Standard LVD-1689M checkpoint](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)
5. If you select **Satellite DINOv3 ViT-L/16 (SAT-493M)**, request access on the model page and run `hf auth login` with a read token for the same account, or select a local folder containing the model's `config.json` and safetensors weights. [SAT-493M model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) · [Hugging Face tokens](https://huggingface.co/settings/tokens)

```bash
python main.py
```

## Workflow

- **New Project** takes separate reference and annotation directories. The form detects the adjacent YOLOv7 workspace, its root `best.pt`, and the extracted ShipRSImageNet V1.1 directory on this workstation. The reference loader selects ShipRSImageNet's horizontal Level 3 COCO splits. It also supports standard COCO detection JSON, Pascal VOC XML and YOLO detection text. COCO IDs map to contiguous YOLO IDs in sorted category order. [ShipRSImageNet V1.1](https://github.com/zzndream/ShipRSImageNet)
- **Finding and editing objects.** Use Alt+Left and Alt+Right to navigate. Scroll to zoom, middle or right drag to pan, and press F to fit. Select a box, drag it to move it, drag a corner to resize it, or press B and drag to draw a new box. Click outside a box to create a SAM proposal. Show Mask overlays SAM's result for the selected box.
- **Confirming objects.** Select a class and click Accept. The inspector suggests a class from five distance-weighted neighbors. Confirmed labels and their embeddings are saved with the project, so later images can use them as neighbors. Changing or deleting a box updates its contribution. An image's own labels are excluded from its votes. Use **Open Project** to reopen a saved JSON project or a review YAML such as `ship-knn-review.yaml`.
- **Analysis** shows reference counts and a class centroid similarity heatmap. Hover over cells to inspect their class names and scores. Classes with zero examples have no similarity readout.

DINOv3 extracts normalized CLS vectors from padded 224 × 224 crops with 10% context per side by default. YOLOv7 supplies box proposals independently of its trained class hierarchy. [BirdsEyeDINO](https://github.com/erygundogdu/BirdsEyeDINO)
