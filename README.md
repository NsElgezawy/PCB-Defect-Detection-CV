# PCB-Defect-Detection-CV
PCB Defect Detection using SURF and Morphological Image Processing

A hybrid computer-vision pipeline for printed-circuit-board defect detection on the
**DeepPCB / PCBData** dataset. A defect-free *template* image and a *test* image of the same
board are registered with **SURF**, compared with **morphological image processing** to find
candidate defect regions, and the regions are then meant to be classified by a **CNN**.

```
template + test ──► SURF registration ──► image differencing ──► morphological methods ──► bounding boxes
                    (aligned test,          + thresholding         (default / top-hat /       (+ predicted class)
                     validity mask,                                 bottom-hat / hit-or-miss
                     homography)                                    / thinning)
                                                                                         └──► CNN classification (data ready, training pending)
```

## Project status

| Stage | Status |
|---|---|
| Data preparation (manifests, group-aware split, CNN crops) | Done |
| SURF registration | Done (per-sample export of outputs) |
| Morphological detection + evaluation | Done (first full run on the test set, see [Results](#results)) |
| CNN model development and training | Pending |
| CNN integration with morphological detection | Pending |
| Full hybrid evaluation (mAP, inference time) | Pending |

## Repository layout

```
PCBData/                        dataset (not tracked by git)
preparation_of_data.ipynb       data preparation for detection and for the CNN
SURF_Registration.ipynb         SURF registration of test image onto template
src/
  morphological_detector.py     detector, SURF-output loader, box helpers, class predictor
  evaluate_morph.py             runs the detector on SURF outputs and scores it against the GT
trainval_manifest.csv           created by preparation_of_data.ipynb
test_manifest.csv               created by preparation_of_data.ipynb
surf_outputs/                   created by SURF_Registration.ipynb (not tracked by git)
outputs/                        created by evaluate_morph.py (not tracked by git)
requirements.txt
```

## 1. Dataset and data preparation (`preparation_of_data.ipynb`)

### Dataset
PCBData (DeepPCB) contains 640x640 image pairs: `<id>_temp.jpg` (defect-free template) and
`<id>_test.jpg` (board with defects). Annotations are text files with one defect per line:
`x_min y_min x_max y_max class_id`.

| Item | Value |
|---|---|
| Groups | 11 |
| Samples | 1,500 (1,000 trainval + 500 test) |
| Annotation files | 1,500 |
| Defects | 10,013 |
| Classes | 6 |

| Class id | Name | Count |
|---|---|---|
| 1 | Open | 1,942 |
| 2 | Short | 1,506 |
| 3 | Mousebite | 1,965 |
| 4 | Spur | 1,625 |
| 5 | Copper | 1,474 |
| 6 | Pin-hole | 1,501 |

### What was done
1. Read `trainval.txt` and `test.txt`, listed all groups and annotation files, and visualised sample
   pairs with ground-truth boxes.
2. Counted defects per class and plotted the class distribution.
3. Built `trainval_manifest.csv` and `test_manifest.csv` (sample id, template / test / annotation
   paths, existence flags). No missing files.
4. Validated every annotation (box inside the image, `x1 < x2`, `y1 < y2`, class in 1..6):
   **0 invalid annotations**.
5. Checked data leakage: no sample id appears in both splits, but 7 groups appear in both
   trainval and test (00041, 13000, 20085, 44000, 50600, 77000, 92000), so a random split would leak.
6. Analysed the defect distribution per group.

### Group-aware split
To avoid leakage, splits are made by **group**:

| Split | Groups | Images |
|---|---|---|
| Train | group00041, group13000, group20085, group92000 | 800 |
| Validation | group44000, group50600, group77000 | 200 |
| Group-disjoint test | group12000, group12100, group12300, group90100 | 332 |

### CNN dataset (defect crops)
- **Positive crops:** each ground-truth box is cropped from the test image with 20 % padding
  (at least 3 px). 8,968 crops (train 5,688 / val 1,185 / group-test 2,095), none skipped.
- **Negative ("no_defect") crops:** 2 random defect-free crops per image (avoiding GT boxes plus a
  20 % margin), 2,664 generated. A quality filter keeps crops with `std >= 15`,
  `edge density >= 0.003` and `0.02 <= black ratio <= 0.98`: **1,459 accepted** (54.8 %).
- **Final dataset: 10,427 crops** (train 6,539 / val 1,362 / group-test 2,526), 7 classes:
  `copper 0, mousebite 1, no_defect 2, open 3, pin-hole 4, short 5, spur 6`.
  Group isolation, unique paths and file existence were asserted.

| Split | copper | mousebite | no_defect | open | pin-hole | short | spur |
|---|---|---|---|---|---|---|---|
| train | 841 | 1157 | 851 | 1059 | 816 | 852 | 963 |
| val | 169 | 222 | 177 | 224 | 215 | 176 | 179 |
| group_test | 316 | 376 | 431 | 447 | 325 | 318 | 313 |

### CNN input pipeline
- Resize to **128x128** keeping the aspect ratio, padded with the median border colour (Lanczos).
- Normalisation computed on the training set only: mean `0.5902`, std `0.4804` (per channel).
- Training augmentation: random 90-degree rotation, horizontal and vertical flips
  (none for validation / test).
- `PCBCropDataset` + `DataLoader` (batch size 32) verified for train, validation and group-test.

## 2. SURF registration (`SURF_Registration.ipynb`)

Registers the **test** image onto the **template** so the two share one coordinate frame and the
difference image shows defects instead of misalignment.

1. Convert to grayscale and detect SURF keypoints and descriptors with `mahotas`
   (threshold 0.1, up to 1,500 points).
2. Match descriptors (Euclidean, cross-check, ratio 0.8).
3. Estimate a **similarity transform** (test -> template) with RANSAC
   (residual threshold 3.0 px, 5,000 trials).
4. Warp the test image into the template frame and build a **validity mask** (pixels that exist in the
   warped image).
5. Evaluate: inlier RMSE, NCC before / after, SSIM after, valid-pixel ratio, plus a checkerboard and
   difference-map report figure.
6. Validate on a synthetic test (known 4 degree rotation + (12, -8) px shift): estimated matrix error
   0.2957, NCC 0.8211 -> 0.9980.

Result on sample `90100000`: 652 / 671 keypoints, 151 matches, 69 inliers (45.7 %), RMSE 1.84 px,
NCC 0.9271 -> 0.9831, SSIM 0.9653, valid pixels 98.5 %.

### Outputs used by the next module
Per sample, `surf_outputs/<sample_id>/registration_data.npz` with `reference_gray`, `moving_gray`
(original test), `aligned_image`, `aligned_gray`, `valid_mask`, `homography` (original test ->
aligned frame), `sample_id`, `group`. A single-sample export (`surf_outputs/registration_data.npz`)
and the PNG/NPY files (`aligned_test.png`, `validity_mask.png`, `homography.npy`) are also supported.

> The notebook exports one sample by default. To evaluate the whole test set, run a loop over
> `test_manifest` that saves one folder per sample (already-finished samples are skipped, failures are
> logged to `surf_failed.csv`).

## 3. Morphological defect detection (`src/`)

`evaluate_morph.py` reads the SURF outputs, runs `MorphologicalDetector`, maps the boxes back to the
original test image and (optionally) scores them against the ground truth.

### Pipeline
1. **Image differencing** between the reference and the SURF-aligned test image. Invalid (warped)
   pixels are filled with the reference so the black warp border never shows up as a defect. A
   *tolerant* difference (`--diff-tolerance`, default 2 px) uses grayscale dilation / erosion so a
   residual mis-registration of a few pixels does not turn every trace edge into a defect.
2. **Thresholding** (`binary`, `otsu` or `adaptive`) to highlight suspicious regions.
3. **Morphological method** (selectable with `--morph-method`):

   | Method | What it does |
   |---|---|
   | `default` | open -> close -> dilate on the binary mask (original behaviour) |
   | `tophat` | white top-hat on both gray images before differencing (small bright details) |
   | `bottomhat` | black-hat on both gray images before differencing (small dark details) |
   | `hitmiss` | hit-or-miss on the mask (isolated specks and holes), then dilate |
   | `thinning` | skeletonise the mask (Zhang-Suen, or `cv2.ximgproc` if available), then dilate |

   `MorphOp` also accepts `tophat`, `bottomhat`, `hitmiss` and `thinning` for custom chains.
4. **Region extraction:** connected components filtered by area, aspect ratio and a minimum
   score (`--min-score`, mean difference of the region's own pixels, 0..1).
5. **Bounding boxes** in the aligned frame, mapped back to the original test frame with the inverse
   homography (the ground truth lives in the original test frame).
6. **Predicted class** per box from a data-driven classifier trained on the trainval annotations
   (no ground truth is copied at prediction time). It is a stop-gap until the CNN stage is integrated.

### Run
```bash
pip install -r requirements.txt

# one method at a time, so the four can be compared

python -m src.evaluate_morph --surf-dir surf_outputs --morph-method default   --output outputs/morph_default
python -m src.evaluate_morph --surf-dir surf_outputs --morph-method tophat    --output outputs/morph_tophat
python -m src.evaluate_morph --surf-dir surf_outputs --morph-method bottomhat --output outputs/morph_bottomhat
python -m src.evaluate_morph --surf-dir surf_outputs --morph-method hitmiss   --min-area 10 --output outputs/morph_hitmiss
python -m src.evaluate_morph --surf-dir surf_outputs --morph-method thinning  --min-area 10 --output outputs/morph_thinning
```
Useful options: `--manifest` (ground truth, default `test_manifest.csv`), `--limit`, `--iou`,
`--diff-threshold`, `--diff-tolerance`, `--min-score`, `--min-area`, `--hat-kernel`,
`--hitmiss-inner / --hitmiss-outer`, `--method-dilate`, `--valid-erode`, `--no-classify`,
`--retrain-classifier`, `--save-maps`, `--save-vis`.

### Outputs (in `--output`)
| File / folder | Content |
|---|---|
| `maps/` | `*_diff.png`, `*_binary_map.png` (binary defect map), `*_regions.png` (detected regions with boxes) |
| `comparisons/` | ground truth vs predictions side by side, labels like `Open 0.42` (class + score) |
| `detections.json` | boxes, scores and predicted classes for every sample |
| `metrics.json` | TP / FP / FN, precision, recall, F1, per-class recall, class accuracy, configuration |
| `per_sample.csv` | TP / FP / FN per sample (worst false-positive samples first) |
| `registration_check.json` | raw vs aligned difference per sample, shift / rotation / scale, whether SURF helped |

## Results

First full run on the test set with `--morph-method default` (IoU 0.3, 494 samples that have SURF
outputs, 2,717 + 393 = 3,110 ground-truth defects):

| TP | FP | FN | Precision | Recall | F1 | Class accuracy (matched boxes) |
|---|---|---|---|---|---|---|
| 2717 | 2926 | 393 | 0.4815 | 0.8736 | 0.6208 | 0.5315 |

| Class | Support | TP | FN | Recall |
|---|---|---|---|---|
| Open | 657 | 507 | 150 | 0.7717 |
| Short | 475 | 397 | 78 | 0.8358 |
| Mousebite | 579 | 499 | 80 | 0.8618 |
| Spur | 478 | 409 | 69 | 0.8556 |
| Copper | 457 | 454 | 3 | 0.9934 |
| Pin-hole | 464 | 451 | 13 | 0.9720 |

Observations:
- The detector localises most defects (recall 0.87); Copper and Pin-hole are almost always found,
  Open is the weakest.
- Precision is low (0.48): many false positives remain, mostly on trace edges where the SURF
  registration leaves a few pixels of residual error. `per_sample.csv` and
  `registration_check.json` show whether a few badly registered samples cause most of them.
- Class accuracy is 0.53 because the class labels come from a simple classifier. Classification is
  the job of the CNN stage.

On one test image (`00041200`), after adding the tolerant difference and score filter, all 5 ground-truth
defects were localised with 5 predictions and no false positive.

Not yet measured: the results of `tophat`, `bottomhat`, `hitmiss` and `thinning` on the full test
set, and the effect of the latest classifier update.

## Roadmap
1. Compare the four morphological methods on the full test set and tune the thresholds.
2. Reduce false positives (better registration, `--diff-tolerance`, `--min-score`, identity fallback
   when SURF does not improve the alignment).
3. Train the CNN on the prepared crops (CrossEntropyLoss, AdamW), save the best checkpoint, report
   accuracy, macro-F1 and the confusion matrix.
4. Integrate the CNN: crop the candidate regions from the aligned test image, classify into the 7
   classes (including *no defect*), apply a confidence threshold, map boxes back to image coordinates.
5. Evaluate the morphological detector, the CNN and the full hybrid pipeline: precision, recall, F1,
   mAP, confusion matrix, false-positive / false-negative analysis, inference time.