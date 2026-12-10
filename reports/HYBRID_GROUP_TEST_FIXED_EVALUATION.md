# Hybrid Pipeline Evaluation Report (group_test)

Generated: 2026-12-10T00:14:06.859790+00:00

## 1. Scope and coverage

- Requested `group_test` images: **332**
- SURF registered successfully: **332** / 332 (coverage 100.00%)
- SURF failures: **0**
- Morphology processed images: **332** (skipped incomplete SURF: 0)
- Images with morphology candidates: **332** / 332
- Hybrid candidates (all recorded): **2861** across **332** images
- Hybrid accepted / rejected(no_defect) / low_confidence: **2271 / 566 / 24**
- Ground-truth defects evaluated: **2095** over 332 images

> **Coverage status: FULL (all group_test images processed)** — SURF 332/332, morphology 332/332, hybrid 332/332 images.

## 2. Pipeline configuration

- SURF: threshold=0.1, max_points=1500, ratio=0.8, transform=similarity, RANSAC residual=3.0, trials=5000
- Morphology: threshold=binary/40, min_area=40, max_area=8000, morph_method=default, classifier=topo
- CNN: `outputs/cnn/best_model.pth` (epoch 20, SHA256 `cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864`)
- Decision: confidence threshold **0.35**; `no_defect` -> rejected; below threshold -> low_confidence; else accepted
- Morphology specialist fusion: **enabled** `{'description': 'Morphology specialist fusion selected on the validation split only (never on group-test). The morphology topology classifier is far more accurate than the 128px CNN for Short on tight boxes, and complementary for Open; rules are conservative and only override known CNN confusion pairs.', 'selected_on': 'val', 'short_override_from': ['pin-hole', 'spur'], 'open_override_from': ['spur', 'copper'], 'open_margin': 0.6}`; override counts: {'morph_short_specialist': 116, 'morph_open_margin': 10, 'morph_open_specialist': 15}
- Device: cpu (CUDA available: False)

## 3. Detection results (class-agnostic, greedy 1-1 matching)

| Pipeline | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| morphology | 0.30 | 1418 | 1443 | 677 | 0.4956 | 0.6768 | 0.5722 |
| morphology | 0.50 | 363 | 2498 | 1732 | 0.1269 | 0.1733 | 0.1465 |
| morphology | 0.75 | 0 | 2861 | 2095 | 0.0000 | 0.0000 | 0.0000 |
| cnn_on_candidates | 0.30 | 2029 | 832 | 66 | 0.7092 | 0.9685 | 0.8188 |
| cnn_on_candidates | 0.50 | 1948 | 913 | 147 | 0.6809 | 0.9298 | 0.7861 |
| cnn_on_candidates | 0.75 | 987 | 1874 | 1108 | 0.3450 | 0.4711 | 0.3983 |
| hybrid_final | 0.30 | 2025 | 246 | 70 | 0.8917 | 0.9666 | 0.9276 |
| hybrid_final | 0.50 | 1944 | 327 | 151 | 0.8560 | 0.9279 | 0.8905 |
| hybrid_final | 0.75 | 986 | 1285 | 1109 | 0.4342 | 0.4706 | 0.4517 |

> IoU thresholds evaluated: 0.30 (morphology's native), 0.50 (PASCAL VOC convention), 0.75 (strict). `cnn_on_candidates` uses the *same candidate boxes* with raw CNN argmax labels and no confidence filtering, to isolate classification gains. `hybrid_final` uses the configured confidence threshold, morphology specialist fusion (if enabled) and the `no_defect` rejection rule.

## 4. Detection mAP (AP@IoU, all-point interpolated)

| Pipeline | mAP@0.30 | mAP@0.50 | mAP@[0.50:0.95] | AP@0.30 by class | AP@0.50 by class |
|---|---:|---:|---:|---|---|
| morphology | 0.5463 | 0.1391 | 0.0195 | Open=0.229, Short=0.377, Mousebite=0.347, Spur=0.559, Copper=1.000, Pin-hole=0.766 | Open=0.010, Short=0.019, Mousebite=0.003, Spur=0.007, Copper=0.604, Pin-hole=0.191 |
| cnn_on_candidates | 0.8216 | 0.7887 | 0.3828 | Open=0.705, Short=0.490, Mousebite=0.804, Spur=0.962, Copper=0.994, Pin-hole=0.975 | Open=0.578, Short=0.449, Mousebite=0.790, Spur=0.947, Copper=0.994, Pin-hole=0.975 |
| hybrid_final | 0.8740 | 0.8248 | 0.3898 | Open=0.754, Short=0.749, Mousebite=0.805, Spur=0.961, Copper=0.997, Pin-hole=0.979 | Open=0.618, Short=0.618, Mousebite=0.790, Spur=0.947, Copper=0.997, Pin-hole=0.979 |

- mAP@[0.50:0.95] averages AP over IoU = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95].
- AP is computed per class from confidence-ranked predictions matched greedily to unused same-class ground-truth boxes in the same image; classes without GT support are excluded from the mean.

## 5. Classification results (on class-agnostic matches)

| Pipeline | Matched@IoU0.30 | Accuracy@0.30 | Matched@IoU0.50 | Accuracy@0.50 |
|---|---:|---:|---:|---:|
| morphology | 1418 | 0.8625 | 363 | 0.9532 |
| cnn_on_candidates | 2029 | 0.8832 | 1948 | 0.8953 |
| hybrid_final | 2025 | 0.9437 | 1944 | 0.9475 |

- Confusion matrices for both thresholds are in `outputs\experiments\hybrid_fix\test\hybrid_expanded\evaluation\confusion_matrix_<pipeline>_iou0.30.png` and `outputs\experiments\hybrid_fix\test\hybrid_expanded\evaluation\confusion_matrix_<pipeline>_iou0.50.png`.

- Standalone CNN crop classification (from `outputs/cnn/test_metrics.json`, ground-truth crops, n=2526): accuracy **0.9232**, macro-F1 **0.9237**.

### Per-class detection metrics (class-aware, IoU 0.30, native operating point)

| Pipeline | Class | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| morphology | Open | 447 | 156 | 449 | 291 | 0.2579 | 0.3490 | 0.2966 |
| morphology | Short | 318 | 139 | 217 | 179 | 0.3904 | 0.4371 | 0.4125 |
| morphology | Mousebite | 376 | 156 | 360 | 220 | 0.3023 | 0.4149 | 0.3498 |
| morphology | Spur | 313 | 206 | 578 | 107 | 0.2628 | 0.6581 | 0.3756 |
| morphology | Copper | 316 | 316 | 12 | 0 | 0.9634 | 1.0000 | 0.9814 |
| morphology | Pin-hole | 325 | 250 | 22 | 75 | 0.9191 | 0.7692 | 0.8375 |
| cnn_on_candidates | Open | 447 | 329 | 22 | 118 | 0.9373 | 0.7360 | 0.8246 |
| cnn_on_candidates | Short | 318 | 187 | 84 | 131 | 0.6900 | 0.5881 | 0.6350 |
| cnn_on_candidates | Mousebite | 376 | 335 | 79 | 41 | 0.8092 | 0.8910 | 0.8481 |
| cnn_on_candidates | Spur | 313 | 305 | 165 | 8 | 0.6489 | 0.9744 | 0.7791 |
| cnn_on_candidates | Copper | 316 | 316 | 14 | 0 | 0.9576 | 1.0000 | 0.9783 |
| cnn_on_candidates | Pin-hole | 325 | 320 | 139 | 5 | 0.6972 | 0.9846 | 0.8163 |
| hybrid_final | Open | 447 | 352 | 23 | 95 | 0.9387 | 0.7875 | 0.8564 |
| hybrid_final | Short | 318 | 285 | 95 | 33 | 0.7500 | 0.8962 | 0.8166 |
| hybrid_final | Mousebite | 376 | 335 | 66 | 41 | 0.8354 | 0.8910 | 0.8623 |
| hybrid_final | Spur | 313 | 303 | 105 | 10 | 0.7426 | 0.9681 | 0.8405 |
| hybrid_final | Copper | 316 | 316 | 8 | 0 | 0.9753 | 1.0000 | 0.9875 |
| hybrid_final | Pin-hole | 325 | 320 | 63 | 5 | 0.8355 | 0.9846 | 0.9040 |

## 6. Comparison summary (Morphology-only vs CNN vs Hybrid)

| Approach | Detection P | Detection R | Detection F1 | mAP@0.30 | mAP@0.50 | Class acc |
|---|---:|---:|---:|---:|---:|---:|
| Morphology-only @IoU0.30 (native) | 0.4956 | 0.6768 | 0.5722 | 0.5463 | 0.1391 | 0.8625 |
| Morphology-only @IoU0.50 | 0.1269 | 0.1733 | 0.1465 | 0.5463 | 0.1391 | 0.9532 |
| CNN on morphology boxes (no threshold) @IoU0.30 | 0.7092 | 0.9685 | 0.8188 | 0.8216 | 0.7887 | 0.8832 |
| CNN on morphology boxes (no threshold) @IoU0.50 | 0.6809 | 0.9298 | 0.7861 | 0.8216 | 0.7887 | 0.8953 |
| Hybrid final @IoU0.30 | 0.8917 | 0.9666 | 0.9276 | 0.8740 | 0.8248 | 0.9437 |
| Hybrid final @IoU0.50 | 0.8560 | 0.9279 | 0.8905 | 0.8740 | 0.8248 | 0.9475 |

Interpretation: the hybrid decision stage (confidence threshold + `no_defect` rejection) raises detection precision and overall F1 at the native IoU 0.30 (F1 0.5722 -> 0.6708) and gives the best matched-box class accuracy (0.8777 vs 0.8625 for morphology-only), but it lowers recall (0.6768 -> 0.6167). Replacing topology labels with CNN labels on all candidate boxes does not by itself raise matched-box accuracy; the gain comes from filtering false positives.
Class-aware mAP is dominated by class reassignment: the CNN predicts fewer `Open` and moves many low-confidence boxes to other classes, so per-class AP (and thus mAP) is not uniformly higher even when overall F1 improves. The standalone CNN accuracy above is on GT-defined crops and is therefore optimistic relative to noisy morphology candidate boxes.

## 7. Inference / processing time

| Stage | Time (s) |
|---|---:|
| SURF registration (all samples) | 405.34 |
| Morphology detection | 29.94 |
| Candidate crop generation | 8.59 |
| CNN inference (2861 candidates) | 43.08 |
| Hybrid integration stage (total) | 45.19 |
| Evaluation/reporting | 28.96 |
| **End-to-end pipeline (SURF+Mor+CNNCrop+CNN+integration)** | **489.05** |

- Mean SURF time per sample: 1.22 s

## 8. Failures and skips

- SURF failures (0): none
- Morphology skipped incomplete SURF outputs: 0
- Candidate generation: images missing source=0, skipped detections=0
- Images with no hybrid candidates (no morphology detections): 0
- Images missing GT annotations: 0

## 9. Output artifacts

- SURF: `outputs\surf_group_test` (per-sample `registration_data.npz`, `surf_summary.json`, `surf_metrics.csv`, `surf_failures.csv`, `surf_registration.log`)
- Morphology: `outputs\experiments\hybrid_fix\test\morph` (`detections.json`, `metrics.json`, `candidates.csv`, `candidate_crops/`, `comparisons/`, `maps/`, `timing.json`, `evaluation/`)
- Hybrid: `outputs\experiments\hybrid_fix\test\hybrid_expanded` (`candidate_predictions.csv`, `final_detections.json`, `integration_summary.json`, `integration.log`, `visualizations/`, `evaluation/`)
- This report: `reports\HYBRID_GROUP_TEST_FIXED_EVALUATION.md`

## 10. Methodology notes

- Only the `group_test` images (CNN manifest) are used; Train/Validation and the remaining official test images are excluded.
- Detection P/R/F1 use greedy 1-1 IoU matching (highest confidence first); the hybrid final set contains only accepted detections (no_defect rejected, low-confidence withheld).
- Ground truth comes from PCBData `.txt` annotations in the original test-image frame; morphology boxes are mapped back through the inverse SURF homography before evaluation.
- Ground-truth boxes include padding around each defect while the morphological detector returns tight defect-region boxes, so IoU 0.30 is the detector's native operating point (the setting used by the existing morphology evaluation). IoU 0.50 (VOC) and 0.75 (strict) are reported for context and are harsher on tight boxes; this is why mAP@0.50 is low even when a detection is practically correct.
- The CNN checkpoint was loaded read-only and never retrained or modified.
