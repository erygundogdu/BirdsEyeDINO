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

## Three-class ship review

Use **Open Project** for an existing review YAML, including a saved VLM project. Keep the project directory, its manifests, bank, annotation files and image paths together. A shared vector cache may live in another directory. The application reads saved CLIP proposals and computes live DINO KNN suggestions separately. It does not invoke CLIP on each click.

### Import and score boxes

Start with a saved DINO Annotator project whose independent reference bank has classes 0 Military, 1 Civil, 2 Cargo in that order. Its annotation image directory must point to the images you want to review. Use an independent training reference for held-out evaluation. The following commands run from the repository root on the gui branch.

~~~bash
python ship_review.py reference/project.json review-margin --labels input/labels --training training.txt
~~~

Mirror the image tree under input/labels with one YOLO detection text file per image, including empty files. In this import mode class 0 and 2 boxes are already assigned. Class 1 means the original Civil group awaiting review, including potential Cargo. List training images in training.txt, one relative key per line using forward slashes, for example train/00032.jpg. Other images stay out of incremental learning. Choose a new output directory for each run.

Open review-margin/review.yaml in the GUI. The Civil minus Cargo margin compares the nearest eligible example of each class across the bank, even when all five neighbors vote Civil. Civil votes below a signed margin of 0.05 are flagged. The small filter uses a longest side of at most 64 pixels. These thresholds are heuristics. Pink boxes show pending batch flags. Alt+N selects the next flag. The live KNN excludes the current image and replaces a training image's examples after edits. Accept saves a decision. Pending boxes survive reopening.

### Run the optional CLIP batch

Confirm examples of all three classes in training images first. Close the source project after saving edits. Then run the following command.

~~~bash
python ship_review.py review-margin/review.yaml review-vlm --vlm
~~~

The command reads training decisions, reuses DINO vectors where available and runs OpenAI CLIP ViT-B/32 on the crops. It fits separate logistic regressions on DINO and CLIP embeddings and combines their logits with CLIP text similarities. The DIOR recipe weights the two classifiers by 0.55 each and the scaled language scores by 0.45. The priority queue uses a maximum ensemble score below 0.75. Scores are uncalibrated. Optional --anchors accepts a CSV with image,row,class_id columns for additional visually reviewed pending training boxes. Row numbers start at zero within each image. Previous dataset-specific selections and manual corrections are not bundled.

Use --clip with a local CLIP checkpoint directory to run without downloading CLIP. Both batch commands default to CPU. Use --cuda to opt into GPU inference when available. The resulting GUI project defaults to CPU. Each run needs sufficient memory for the crop embeddings. Keep output directories outside the repository.

Open review-vlm/review.yaml. The VLM draft initializes the class selector. Question marks indicate automatic proposals. The KNN inspector can disagree with the draft. Review priority boxes first and use All images to see the entire collection.

- YOLO/labels holds the full draft export and updates when edits are saved.
- labels holds confirmed decisions for edited images. Only confirmed training rows can enter the incremental KNN bank.
- progress preserves partial review state. The batch CSV and snapshot record the initial pass.
- The separate label_ship_datasets.py utility is for the legacy Level 2 subtype conversion workflow. It accepts its own predicted labels automatically. Use ship_review.py for the three-class draft workflow.

Run offline regression tests with python -m unittest discover -s tests -v. They use synthetic vectors and require no downloaded models.
