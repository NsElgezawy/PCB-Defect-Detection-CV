# CNN Dataset Audit Report

**Project:** PCB-Defect-Detection-CV
**Stage audited:** CNN dataset readiness (post data-preparation, pre-training)
**Primary source of truth:** `cnn_crops/cnn_manifest_clean.csv`
**Audit date:** 2026-12-09

---

## 1. Executive Summary

The CNN dataset is **structurally ready for training**. The clean manifest contains **10,427 crops** across **7 classes**, including a real **`no_defect`** class with **1,459 samples**. All manifest paths resolve to existing files, all positive bounding boxes are valid and contained in their crop and source image, and all images are readable 3-channel RGB JPEGs. The Train/Validation/Test splits are **group-disjoint** and show **no sample-ID, crop-path, region, or file-content leakage**.

The dataset is **mildly imbalanced but not missing any class** (max/min ratio 1.32x). The main readiness gaps are **downstream artifacts, not raw data**: there is no CNN training script, model checkpoint, inference/integration script, evaluation script, or persisted normalization/class-mapping file in the project. Morphology outputs exist but cover only **one image / six candidate crops**, which is enough for a format proof-of-concept but not for a full integration or test evaluation.

**Verdict:** Data **ready** for CNN training; end-to-end CNN integration/evaluation **not yet ready** because the model and evaluation pipeline are absent.

---

## 2. Dataset Statistics

### 2.1 Files and counts

| Item | Count |
|---|---:|
| Rows in `cnn_manifest_clean.csv` (authoritative) | **10,427** |
| Rows in `cnn_manifest.csv` (pre-filter, includes rejected negatives) | 11,632 |
| Rows in `crops_manifest.csv` (positive defect crops only) | 8,968 |
| Positive defect crops | **8,968** |
| `no_defect` crops (accepted) | **1,459** |
| Rejected negative crops still on disk | 1,205 |
| Image files on disk under `cnn_crops/` | 11,632 |
| Rows in `trainval_manifest.csv` | 1,000 |
| Rows in `test_manifest.csv` | 500 |
| Source PCB image pairs (trainval + test) | 1,500 (3,000 images) |
| Unique source samples used by CNN splits | **1,332** |

### 2.2 Split sizes

| Split | Crops | Unique source samples | Groups |
|---|---:|---:|---|
| Train | **6,539** | 800 | `group00041`, `group13000`, `group20085`, `group92000` |
| Validation | **1,362** | 200 | `group44000`, `group50600`, `group77000` |
| Group-disjoint Test | **2,526** | 332 | `group12000`, `group12100`, `group12300`, `group90100` |
| **Total** | **10,427** | **1,332** | 11 groups |

> The official `test_manifest.csv` has 500 samples, but 168 belong to groups that also appear in trainval. The CNN preparation code correctly keeps only the **332 group-disjoint test samples** (`TEST_ONLY_GROUPS`).

---

## 3. Class Distribution Table

| Class | Class index (notebook `CLASS_TO_IDX`) | Manifest `class_id` | Train | Val | Group-test | Total | % of total |
|---|---:|---:|---:|---:|---:|---:|---:|
| copper | 0 | 5 | 841 | 169 | 316 | **1,326** | 12.72% |
| mousebite | 1 | 3 | 1,157 | 222 | 376 | **1,755** | 16.83% |
| no_defect | 2 | 0 | 851 | 177 | 431 | **1,459** | 13.99% |
| open | 3 | 1 | 1,059 | 224 | 447 | **1,730** | 16.59% |
| pin-hole | 4 | 6 | 816 | 215 | 325 | **1,356** | 13.00% |
| short | 5 | 2 | 852 | 176 | 318 | **1,346** | 12.91% |
| spur | 6 | 4 | 963 | 179 | 313 | **1,455** | 13.95% |
| **Total** | — | — | **6,539** | **1,362** | **2,526** | **10,427** | 100% |

### 3.1 Class presence and balance

- **All 7 classes are present**, including **`no_defect`** in every split.
- Largest class: `mousebite` (1,755, 16.83%). Smallest: `copper` (1,326, 12.72%).
- **Imbalance ratio (max/min): 1.32x** — mild. No class is missing or critically underrepresented.
- Per-split class shares are consistent (roughly 12–18% each), so no split is dominated by one class.
- **Important:** the manifest `class_id` is the original PCBData label (no_defect=0, open=1, short=2, mousebite=3, spur=4, copper=5, pin-hole=6). The notebook **remaps names to training indices** (`CLASS_TO_IDX`). Training/inference code must use `class_name -> CLASS_TO_IDX`, not the manifest `class_id`, or labels will be wrong.

---

## 4. Data Integrity Results

### 4.1 Paths

| Check | Result |
|---|---|
| `cnn_manifest_clean.csv` crop paths present | **10,427 / 10,427 (0 missing)** |
| `cnn_manifest.csv` crop paths present | 11,632 / 11,632 (0 missing) |
| `crops_manifest.csv` crop paths present | 8,968 / 8,968 (0 missing) |
| `trainval_manifest.csv` template/test/annotation present | 1,000 / 1,000 each (0 missing) |
| `test_manifest.csv` template/test/annotation present | 500 / 500 each (0 missing) |
| Source images missing | **0** |

The 1,205 extra image files on disk are rejected negative crops that were quality-filtered out and intentionally excluded from `cnn_manifest_clean.csv`. They are harmless but should not be referenced by training.

### 4.2 Image properties

- Format: **all `.jpg`**, mode **RGB**, **3 channels**.
- Resolution: variable crop sizes, **1,837 distinct sizes**.
  - Width: min 28, median 50, mean 54.9, p95 89, max 242.
  - Height: min 23, median 46, mean 50.1, p95 79, max 213.
  - Most common size: `45x45` (63 crops).
- Some crops exceed the 128x128 input size and will be downscaled; small crops will be upscaled by the preprocessing pipeline.
- Source PCB images are uniformly **640x640**, 3,000 images checked.
- Unreadable/corrupt crop files: **0**.

### 4.3 Bounding boxes

- Positive crops checked: **8,968**.
- Invalid boxes (non-positive area, malformed, missing): **0**.
- Boxes not fully contained in their crop: **0**.
- Boxes outside the 640x640 source image: **0**.
- Negative `no_defect` rows intentionally have **empty `bbox_*` fields** (they are background patches, not annotated defects).
- Crop dimensions in the manifest match the actual saved image dimensions for all checked positives.

### 4.4 Crop-to-source correspondence

Because crops are saved as JPEG, exact pixel equality is not expected. Using a mean-absolute-difference tolerance:

| Check | Checked | Bad | Mean diff | Max diff |
|---|---:|---:|---:|---:|
| `no_defect` crops vs. source region | 1,459 | **0** | 0.30 | 1.29 |
| Positive crops vs. source region (sample) | 600 | **0** | 0.43 | 1.11 |

All checked crops faithfully correspond to their declared source coordinates.

---

## 5. Data Leakage Analysis

| Leakage check | Result |
|---|---|
| Group overlap Train ↔ Val | **None** |
| Group overlap Train ↔ Test | **None** |
| Group overlap Val ↔ Test | **None** |
| Sample-ID overlap across splits | **0** |
| Duplicate crop paths in clean manifest | **0** |
| Identical file content across splits | **0** |
| Same source region `(sample_id, crop_x1, crop_y1, crop_x2, crop_y2)` across splits | **0** |
| Duplicate file content within any split | **0** |
| Trainval/test sample-ID overlap | **0** |

The split is **strictly group-disjoint**. This is the correct design for PCB defect datasets, where near-identical boards from the same group would otherwise inflate test performance.

**Caveat:** The raw `test_manifest.csv` (500 samples) shares 7 groups with trainval (`group00041`, `group13000`, `group20085`, `group44000`, `group50600`, `group77000`, `group92000`; 168 samples). These are **correctly excluded** from the CNN test split. Do not evaluate the CNN on all 500 official test samples without flagging this group leakage.

---

## 6. Preprocessing Configuration

Extracted from `preparation_of_data.ipynb` (notebook is the only place these are defined).

| Setting | Value |
|---|---|
| Input size | **128 x 128** |
| Resize | Aspect-preserving resize to fit 128x128 using **LANCZOS**, then pad to 128x128 |
| Padding color | **Median border color** of the original crop (per-image background estimate) |
| Color mode | RGB (source PCB images are grayscale replicated to 3 channels) |
| Training augmentation | Random 90° rotation (0/90/180/270); horizontal flip p=0.5; vertical flip p=0.5 |
| Validation/Test augmentation | None |
| Tensor conversion | `ToTensor()` → values in [0, 1] |
| Normalization | `Normalize(mean, std)` with training-set statistics |
| Computed train mean (RGB) | **[0.590243, 0.590243, 0.590243]** |
| Computed train std (RGB) | **[0.480388, 0.480388, 0.480388]** |
| Statistics basis | 6,539 train crops; 107,134,976 pixels |
| Batch size | 32 |
| Num workers | Defined in notebook DataLoaders (not persisted in a config file) |

**Train/inference consistency:** The notebook's `PCBCropDataset` applies the same `resize_with_padding` + `ToTensor` + `Normalize` for train, val, and test; augmentation is enabled only for training. This is correct and can be reused at inference.

**Gaps:**
- Normalization statistics are **recomputed at notebook runtime** and **not saved to a file**. They must be frozen (e.g. `normalization.json`) so training and inference use identical values.
- `CLASS_TO_IDX` is defined only in the notebook. Save it (e.g. `class_mapping.json`) for inference/evaluation.
- Because all three RGB channels are identical for this grayscale-derived dataset, per-channel stats collapsing to one value is expected, not a bug.

---

## 7. No-Defect Status

### 7.1 Presence and counts

| Split | `no_defect` crops |
|---|---:|
| Train | 851 |
| Validation | 177 |
| Group-test | 431 |
| **Total** | **1,459** |

- Unique source samples contributing negatives: **974**.
- These are accepted negatives from `cnn_manifest.csv` (2,664 generated → 1,459 accepted → 1,205 rejected).

### 7.2 Are they genuine no-defect samples?

The negatives were generated by the notebook as random background patches that:

1. Are sampled at realistic positive-crop sizes.
2. Are **blocked from overlapping any annotated defect plus a 20% margin**.
3. Pass a quality filter: grayscale std ≥ 15, Canny edge density ≥ 0.003, and black-pixel ratio between 0.02 and 0.98.

Independent audit results:

- Negatives overlapping any expanded GT defect box: **0 / 1,459**.
- Negatives whose crop pixels match their declared source region: **1,459 / 1,459** (mean diff 0.30).
- No empty, corrupt, or mislabeled crop files found.

**Conclusion:** They are valid **background / no-defect** patches and are not defect crops mislabeled as `no_defect`.

**Caveat:** "No defect" here means **no annotated defect and no near-defect neighborhood**. The patches come from defect-bearing test images, so rare unannotated visual anomalies cannot be ruled out. For a stronger negative class, add crops from genuinely defect-free boards if such source images become available, or increase the margin and quality thresholds. This can be done by generating **additional** negatives in a new manifest — no existing data needs to be modified.

---

## 8. Morphology Integration Readiness

### 8.1 Available morphology outputs (`outputs/morph/`)

| Artifact | Content | Status |
|---|---|---|
| `detections.json` | 1 image (`90100000`), 6 detections | Present |
| `candidates.csv` | 6 candidate regions with bbox, crop coords, score, class | Present |
| `candidate_crops/90100000/` | 6 JPEG candidate crops | Present |
| `maps/` | `*_diff.png`, `*_binary_map.png`, `*_regions.png` | Present |
| `comparisons/` | `90100000.jpg` (GT vs. prediction) | Present |
| `metrics.json`, `registration_check.json` | Single-sample metrics | Present |

### 8.2 Data format for CNN integration

`detections.json` is a dictionary keyed by image ID:

```json
{
  "90100000": [
    {"box": [x1, y1, x2, y2], "score": 0.7341, "class_id": 1, "class": "Open"}
  ]
}
```

`candidates.csv` columns: `image_id`, `defect_idx`, `class_id`, `class_name`, `score`, `bbox_x1..y2`, `crop_x1..y2`, `crop_width`, `crop_height`, `crop_path`, `source_test_path`.

This is directly consumable by a CNN inference stage: load each `crop_path`, apply the identical `resize_with_padding` + normalization, run the model, and compare/override the morphology class.

### 8.3 Gaps and cautions

- Only **1 image / 6 candidate crops** are available. This is a proof-of-concept, not a test set.
- Morphology class names use display capitalization (`Open`, `Pin-hole`), while training keys are lowercase (`open`, `pin-hole`). Normalize names before lookup.
- Candidate crops come from the **original test frame**; CNN training crops are also from the original test frame, so the frame is consistent.
- No confidence calibration or rejection threshold is defined for using CNN predictions over morphology predictions.
- The morphology stage requires SURF outputs; only sample `90100000` currently has them. Full test-set morphological evaluation needs SURF outputs for the remaining 331 group-test samples.

---

## 9. Missing Requirements

### 9.1 Blocking for end-to-end CNN integration/evaluation

1. **CNN model definition and training script** — none exists in `src/`; only morphology scripts are present.
2. **Trained model checkpoint** — no `.pt`, `.pth`, `.onnx`, `.pkl`, or `.ckpt` files in the project.
3. **Inference/integration script** — no code to classify `cnn_crops` or morphology candidate crops, and no mapping of predictions back to image IDs/boxes.
4. **Evaluation script** — no accuracy, precision/recall/F1, per-class metrics, or confusion matrix generation for the CNN.
5. **Persisted preprocessing artifacts** — normalization mean/std and `CLASS_TO_IDX` are not saved to files; they exist only in notebook runtime state.

### 9.2 Recommended but non-blocking

6. Expand SURF registration outputs to all group-disjoint test samples (332) so morphology and CNN can be evaluated at scale.
7. Add a manifest/split file with explicit `class_index` column derived from `CLASS_TO_IDX` to remove ambiguity with the manifest's native `class_id`.
8. Move or clearly mark the 1,205 rejected negative crops so they cannot be accidentally loaded by a recursive directory-based loader.
9. Add optional class weighting or sampling for the mild `mousebite` vs `copper` imbalance.
10. Consider GPU training; current environment has **torch 2.11.0+cpu**, CUDA unavailable, so training on 6,539 crops will be slower but feasible.

### 9.3 No issues found in

- Missing crop files, corrupt images, invalid bounding boxes, missing annotations.
- Split leakage (group, sample, path, region, or content).
- Missing classes (all 7 present, including `no_defect`).
- Crops not matching their source images.

---

## 10. Final Readiness Assessment

| Area | Status | Notes |
|---|---|---|
| Manifest completeness | **Ready** | 10,427 rows, all paths valid, no missing files |
| Class coverage | **Ready** | 7/7 classes, `no_defect` 1,459 samples |
| Class balance | **Ready (mild imbalance)** | Max/min 1.32x; optional class weighting |
| Data integrity | **Ready** | Valid images, boxes, crop/source correspondence |
| Leakage control | **Ready** | Group-disjoint, no sample/path/content overlap |
| Preprocessing definition | **Ready but not persisted** | 128x128, LANCZOS + median padding, mean/std computed |
| No-defect authenticity | **Ready with caveat** | Valid background patches; synthetic negatives from test images |
| Morphology integration data | **Partial** | 1 image / 6 crops only; format usable |
| Training pipeline | **Missing** | No model/training script or checkpoint |
| Inference pipeline | **Missing** | No integration or batch inference script |
| Evaluation pipeline | **Missing** | No CNN evaluation/metrics script |

### Overall verdict

- **Is the data ready for CNN training?** **Yes.** The dataset itself is clean, complete, class-balanced enough, leakage-free, and correctly formatted for the notebook's preprocessing.
- **Is the project ready for full CNN integration and testing?** **No.** The model, training, inference, evaluation, and persisted preprocessing configuration must be implemented first.
- **What must be resolved first?**
  1. Save `normalization.json` with the computed mean/std and `class_mapping.json` with `CLASS_TO_IDX`.
  2. Implement and run CNN training, producing a checkpoint.
  3. Implement inference that applies identical preprocessing and outputs per-crop predictions.
  4. Implement CNN evaluation on the 2,526 group-disjoint test crops.
  5. For morphological end-to-end evaluation, generate SURF outputs for the remaining test samples.

### Files that need to be prepared

| File | Purpose | Priority |
|---|---|---|
| `normalization.json` (or equivalent) | Freeze train mean/std for inference | High |
| `class_mapping.json` (or equivalent) | Freeze class-name → index mapping | High |
| CNN training script (e.g. `src/train_cnn.py`) | Train the classifier | High |
| Model checkpoint (e.g. `outputs/cnn/model.pt`) | Reusable trained weights | High |
| Inference/integration script (e.g. `src/integrate_cnn.py`) | Classify crops and export predictions | High |
| Evaluation script (e.g. `src/evaluate_cnn.py`) | Metrics, confusion matrix, per-class report | High |
| Additional SURF outputs under `surf_outputs/<sample_id>/` | Full-set morphological evaluation | Medium |
| Updated/annotated split manifest with explicit `class_index` | Remove label ambiguity | Medium |
