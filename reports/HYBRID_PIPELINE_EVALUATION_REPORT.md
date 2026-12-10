# Hybrid Pipeline Evaluation Report (Group-Disjoint Test)

Generated: 2026-12-09T11:17:20.343514+00:00

## 1. Scope and coverage

- Requested group-disjoint test images: **332**
- SURF registered successfully: **332** / 332 (coverage 100.00%)
- SURF failures: **0**
- Morphology processed images: **332** (skipped incomplete SURF: 0)
- Images with morphology candidates: **332** / 332
- Hybrid candidates (all recorded): **2861** across **332** images
- Hybrid accepted / rejected(no_defect) / low_confidence: **1757 / 658 / 446**
- Ground-truth defects evaluated: **2095** over 332 images

> **Coverage status: FULL (all group-test images processed)** — SURF 332/332, morphology 332/332, hybrid 332/332 images.

## 2. Pipeline configuration

- SURF: threshold=0.1, max_points=1500, ratio=0.8, transform=similarity, RANSAC residual=3.0, trials=5000
- Morphology: threshold=binary/40, min_area=40, max_area=8000, morph_method=default, classifier=topo
- CNN: `outputs/cnn/best_model.pth` (epoch 20, SHA256 `cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864`)
- Decision: confidence threshold **0.6**; `no_defect` -> rejected; below threshold -> low_confidence; else accepted
- Device: cpu (CUDA available: False)

## 3. Detection results (class-agnostic, greedy 1-1 matching)

| Pipeline | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| morphology | 0.30 | 1418 | 1443 | 677 | 0.4956 | 0.6768 | 0.5722 |
| morphology | 0.50 | 363 | 2498 | 1732 | 0.1269 | 0.1733 | 0.1465 |
| morphology | 0.75 | 0 | 2861 | 2095 | 0.0000 | 0.0000 | 0.0000 |
| cnn_on_candidates | 0.30 | 1418 | 1443 | 677 | 0.4956 | 0.6768 | 0.5722 |
| cnn_on_candidates | 0.50 | 363 | 2498 | 1732 | 0.1269 | 0.1733 | 0.1465 |
| cnn_on_candidates | 0.75 | 0 | 2861 | 2095 | 0.0000 | 0.0000 | 0.0000 |
| hybrid_final | 0.30 | 1292 | 465 | 803 | 0.7353 | 0.6167 | 0.6708 |
| hybrid_final | 0.50 | 351 | 1406 | 1744 | 0.1998 | 0.1675 | 0.1822 |
| hybrid_final | 0.75 | 0 | 1757 | 2095 | 0.0000 | 0.0000 | 0.0000 |

> IoU thresholds evaluated: 0.30 (morphology's native), 0.50 (PASCAL VOC convention), 0.75 (strict). `cnn_on_candidates` uses the *same boxes* as morphology with CNN class labels and no confidence filtering, to isolate classification gains.

## 4. Detection mAP (AP@IoU, all-point interpolated)

| Pipeline | mAP@0.30 | mAP@0.50 | mAP@[0.50:0.95] | AP@0.30 by class | AP@0.50 by class |
|---|---:|---:|---:|---|---|
| morphology | 0.5463 | 0.1391 | 0.0195 | Open=0.229, Short=0.377, Mousebite=0.347, Spur=0.559, Copper=1.000, Pin-hole=0.766 | Open=0.010, Short=0.019, Mousebite=0.003, Spur=0.007, Copper=0.604, Pin-hole=0.191 |
| cnn_on_candidates | 0.5119 | 0.1147 | 0.0168 | Open=0.164, Short=0.190, Mousebite=0.414, Spur=0.442, Copper=0.931, Pin-hole=0.932 | Open=0.008, Short=0.026, Mousebite=0.000, Spur=0.003, Copper=0.511, Pin-hole=0.140 |
| hybrid_final | 0.4978 | 0.1140 | 0.0167 | Open=0.146, Short=0.176, Mousebite=0.395, Spur=0.433, Copper=0.909, Pin-hole=0.930 | Open=0.008, Short=0.026, Mousebite=0.000, Spur=0.003, Copper=0.507, Pin-hole=0.140 |

- mAP@[0.50:0.95] averages AP over IoU = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95].
- AP is computed per class from confidence-ranked predictions matched greedily to unused same-class ground-truth boxes in the same image; classes without GT support are excluded from the mean.

## 5. Classification results (on class-agnostic matches)

| Pipeline | Matched@IoU0.30 | Accuracy@0.30 | Matched@IoU0.50 | Accuracy@0.50 |
|---|---:|---:|---:|---:|
| morphology | 1418 | 0.8625 | 363 | 0.9532 |
| cnn_on_candidates | 1418 | 0.8357 | 363 | 0.9311 |
| hybrid_final | 1292 | 0.8777 | 351 | 0.9544 |

- Confusion matrices for both thresholds are in `outputs/hybrid_group_test/evaluation/confusion_matrix_<pipeline>_iou0.30.png` and `..._iou0.50.png`.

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
| cnn_on_candidates | Open | 447 | 97 | 73 | 350 | 0.5706 | 0.2170 | 0.3144 |
| cnn_on_candidates | Short | 318 | 68 | 24 | 250 | 0.7391 | 0.2138 | 0.3317 |
| cnn_on_candidates | Mousebite | 376 | 222 | 350 | 154 | 0.3881 | 0.5904 | 0.4684 |
| cnn_on_candidates | Spur | 313 | 172 | 282 | 141 | 0.3789 | 0.5495 | 0.4485 |
| cnn_on_candidates | Copper | 316 | 305 | 60 | 11 | 0.8356 | 0.9652 | 0.8957 |
| cnn_on_candidates | Pin-hole | 325 | 321 | 229 | 4 | 0.5836 | 0.9877 | 0.7337 |
| hybrid_final | Open | 447 | 83 | 60 | 364 | 0.5804 | 0.1857 | 0.2814 |
| hybrid_final | Short | 318 | 62 | 16 | 256 | 0.7949 | 0.1950 | 0.3131 |
| hybrid_final | Mousebite | 376 | 206 | 204 | 170 | 0.5024 | 0.5479 | 0.5242 |
| hybrid_final | Spur | 313 | 166 | 132 | 147 | 0.5570 | 0.5304 | 0.5434 |
| hybrid_final | Copper | 316 | 297 | 38 | 19 | 0.8866 | 0.9399 | 0.9124 |
| hybrid_final | Pin-hole | 325 | 320 | 173 | 5 | 0.6491 | 0.9846 | 0.7824 |

## 6. Comparison summary (Morphology-only vs CNN vs Hybrid)

| Approach | Detection P | Detection R | Detection F1 | mAP@0.30 | mAP@0.50 | Class acc |
|---|---:|---:|---:|---:|---:|---:|
| Morphology-only @IoU0.30 (native) | 0.4956 | 0.6768 | 0.5722 | 0.5463 | 0.1391 | 0.8625 |
| Morphology-only @IoU0.50 | 0.1269 | 0.1733 | 0.1465 | 0.5463 | 0.1391 | 0.9532 |
| CNN on morphology boxes (no threshold) @IoU0.30 | 0.4956 | 0.6768 | 0.5722 | 0.5119 | 0.1147 | 0.8357 |
| CNN on morphology boxes (no threshold) @IoU0.50 | 0.1269 | 0.1733 | 0.1465 | 0.5119 | 0.1147 | 0.9311 |
| Hybrid final @IoU0.30 | 0.7353 | 0.6167 | 0.6708 | 0.4978 | 0.1140 | 0.8777 |
| Hybrid final @IoU0.50 | 0.1998 | 0.1675 | 0.1822 | 0.4978 | 0.1140 | 0.9544 |

Interpretation: the hybrid decision stage (confidence threshold + `no_defect` rejection) raises detection precision and overall F1 at the native IoU 0.30 (F1 0.5722 -> 0.6708) and gives the best matched-box class accuracy (0.8777 vs 0.8625 for morphology-only), but it lowers recall (0.6768 -> 0.6167). Replacing topology labels with CNN labels on all candidate boxes does not by itself raise matched-box accuracy; the gain comes from filtering false positives.
Class-aware mAP is dominated by class reassignment: the CNN predicts fewer `Open` and moves many low-confidence boxes to other classes, so per-class AP (and thus mAP) is not uniformly higher even when overall F1 improves. The standalone CNN accuracy above is on GT-defined crops and is therefore optimistic relative to noisy morphology candidate boxes.

## 7. Inference / processing time

| Stage | Time (s) |
|---|---:|
| SURF registration (all samples) | 405.34 |
| Morphology detection | 29.94 |
| Candidate crop generation | 8.59 |
| CNN inference (2861 candidates) | 48.46 |
| Hybrid integration stage (total) | 55.22 |
| Evaluation/reporting | 11.76 |
| **End-to-end pipeline (SURF+Mor+CNNCrop+CNN+integration)** | **499.08** |

- Mean SURF time per sample: 1.22 s

## 8. Failures and skips

- SURF failures (0): none
- Morphology skipped incomplete SURF outputs: 0
- Candidate generation: images missing source=0, skipped detections=0
- Images with no hybrid candidates (no morphology detections): 0
- Images missing GT annotations: 0

## 9. Output artifacts

- SURF: `outputs/surf_group_test/` (per-sample `registration_data.npz`, `surf_summary.json`, `surf_metrics.csv`, `surf_failures.csv`, `surf_registration.log`)
- Morphology: `outputs/morph_group_test/` (`detections.json`, `metrics.json`, `candidates.csv`, `candidate_crops/`, `comparisons/`, `maps/`, `timing.json`, `evaluation/`)
- Hybrid: `outputs/hybrid_group_test/` (`candidate_predictions.csv`, `final_detections.json`, `integration_summary.json`, `integration.log`, `visualizations/`, `evaluation/`)
- This report: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\reports\HYBRID_PIPELINE_EVALUATION_REPORT.md`

## 10. Methodology notes

- Only the 332 group-disjoint test images (CNN manifest `split=group_test`) are used; Train/Validation and the remaining official test images are excluded.
- Detection P/R/F1 use greedy 1-1 IoU matching (highest confidence first); the hybrid final set contains only accepted detections (no_defect rejected, low-confidence withheld).
- Ground truth comes from PCBData `.txt` annotations in the original test-image frame; morphology boxes are mapped back through the inverse SURF homography before evaluation.
- Ground-truth boxes include padding around each defect while the morphological detector returns tight defect-region boxes, so IoU 0.30 is the detector's native operating point (the setting used by the existing morphology evaluation). IoU 0.50 (VOC) and 0.75 (strict) are reported for context and are harsher on tight boxes; this is why mAP@0.50 is low even when a detection is practically correct.
- The CNN checkpoint was loaded read-only and never retrained or modified.
