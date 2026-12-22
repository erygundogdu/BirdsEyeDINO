# Multi-scale ship review

Use the combined three-class project produced from ShipRSImageNet, DIOR and Bartin. It must have a review source, a reference.csv, a satellite DINOv3 bank and cached vectors. The scripts reuse the source image directory. They write labels, features and review state to a separate output directory. The OpenAI CLIP ViT-B/32 checkpoint must be available locally.

Run from the GUI repository in the TRAIN environment. The first command creates a new directory. Omit --latest if the combined project already has the latest DIOR edits. The optional --cuda flag limits the CLIP allocator to 18% of GPU memory and falls back to CPU when free memory is low.

```powershell
python multiscale_review.py ../Ship_3Class_Training/review/combined-review.yaml ../Ship_Multiscale --latest ../Ship_DIOR_VLM/vlm-review.yaml --cuda
python multiscale_export.py ../Ship_Multiscale --source ../Ship_3Class_Training/review/combined-review.yaml --prepare
```

Open review.yaml in the GUI. Use All datasets or select DIOR, Bartin or ShipRSImageNet. A question mark indicates a full YOLO draft awaiting confirmation. Pink highlights mark disagreement between CLIP and DINO or a top-two ensemble gap below 0.15. The CSV contains raw class cosines, combined scores and KNN vote shares in Military, Civil, Cargo order.

## Decisions

- The DINO bank includes all confirmed ShipRS labels and confirmed DIOR training labels. Current-image examples are excluded. ShipRS validation and test labels are also used as references, so this project cannot measure independent ShipRS performance. Bartin labels are accepted as Civil and excluded from the bank.
- DIOR class 0 is retained. Pending DIOR boxes represent the original nonmilitary class and are split into Civil or Cargo. All three classes remain available for manual edits. Unconfirmed ShipRS boxes use all three candidates.
- OpenAI CLIP ViT-B/32 uses warship, civilian ship and cargo ship. Each box expands about its center by 1, 1.5 and 3 on each axis and is resized to 224 square. Cosines are averaged with weights 0.50, 0.30 and 0.20, then scaled by 100 before softmax over allowed classes.
- The final score is 55% inverse-distance weighted 5-NN votes and 45% CLIP. These are heuristic scores. No linear probe is trained.
- Accepting, correcting or deleting a training label replaces that image's KNN entries. Opening another image updates the pending predictions and its YOLO export from the current bank. The encoders stay frozen. Automatic predictions never enter the bank.

## Refresh

After a review session, close the project and run the following command to update all remaining drafts, flags, decisions.csv and YOLO/labels from the current confirmations. The labels folder at the project root contains only confirmed labels.

```powershell
python multiscale_export.py ../Ship_Multiscale
```
