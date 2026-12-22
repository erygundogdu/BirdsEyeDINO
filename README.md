# BirdsEyeDINO

Review ship bounding boxes in aerial imagery, correct **Military**, **Civil** and **Cargo** labels, and export YOLO annotations.

![DIOR ship boxes and the selected vessel’s class scores](docs/images/dior-review.png)

## How the ensemble labels a ship

- **DINOv3 Satellite (55%)** finds the five nearest confirmed examples and weights their votes by distance. Confirmed training edits update the bank. The current image cannot vote for itself.
- **CLIP (45%)** compares each ship with `warship`, `civilian ship` and `cargo ship`. It combines the tight box and two wider views (1×, 1.5×, 3×) with weights of 50%, 30% and 20%.

In DIOR, existing nonmilitary boxes are split between Civil and Cargo. A **?** marks an automatic label. **Pink boxes** flag model disagreement or a gap below 0.15 between the top two ensemble scores. Select a box, check the scores, then choose a class and click **Accept**.

![ShipRSImageNet bounding boxes in the annotation workspace](docs/images/shiprs-review.png)

## Run

```bash
python -m pip install -r requirements.txt
python main.py
```

Choose **Open Project** and select `review.yaml`. The full export is in `YOLO/labels/`. See the [multi-scale setup guide](docs/multiscale.md) to prepare a project or refresh all predictions.
