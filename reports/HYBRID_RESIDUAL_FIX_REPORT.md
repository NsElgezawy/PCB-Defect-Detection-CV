# Hybrid Residual Fix Report

Date: 2026-12-10
Scope: residual Open/Short/classification/detection errors after the earlier
1.6x expansion + fusion fix.

## 1. Outcome

Adopted:

1. **D8 test-time augmentation** in CNN inference: average softmax over the eight
   dihedral views. Optional `--tta {none,d4,d8}`; validation-selected value is
   `d8`. Default stays `none` for backward compatibility.
2. **Gated identity fallback** when SURF fails on near-identical low-texture
   pairs (mean absolute gray difference <= 2.0). No transform is invented for
   genuinely misaligned images.
3. **Reproducibility fix** in `src/run_morph_group_test.py`: candidate generation
   now explicitly uses the validated crop recipe (`expand-factor 1.6`,
   `min-pad 3`, `inclusive-end`).
4. **Report text fix** in `src/evaluate_hybrid.py`: no more hard-coded stale
   numbers; detection (class-agnostic) and classification (class-aware) are
   labelled explicitly.

Tested and **rejected**:

- Binary threshold 40 -> 30. Improved validation, regressed the group-test
  diagnostic (detection F1@0.30 0.9276 -> 0.9220, Short F1 0.8166 -> 0.8052).
- Aspect-ratio relaxation (6 -> 8/10), `min_area` 20, `min_thickness` 1.0,
  thresholds 20 and below, Open margin changes, Short override subsets.
- CNN retraining / checkpoint replacement (not attempted this pass; checkpoint
  unchanged).

## 2. Final configuration

| Stage | Setting |
|---|---|
| SURF | threshold 0.1, max_points 1500, ratio 0.8, similarity, RANSAC residual 3.0, trials 5000; identity fallback if MAD <= 2.0 |
| Morphology | binary threshold 40, min_area 40, max_area 8000, open3/close5/dilate3 ellipse, diff_tolerance 2, min_score 0.25, min_thickness 1.5, valid_erode 3, topo classifier |
| Candidates | expansion 1.6, min_pad 3, inclusive_end, pad_fraction 0.20 |
| CNN | `outputs/cnn/best_model.pth` (epoch 20, SHA256 `cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864`), D8 TTA |
| Decision | confidence 0.35, no_defect rejected |
| Fusion | `configs/hybrid_fusion_val.json`: short from pin-hole+spur, open from spur+copper, open_margin 0.6 |

## 3. Validation results

Validation is 200 images / 1185 GT after the SURF fallback. Baseline row is the
previous 197-image configuration that had 3 SURF failures; it is shown for
context only. The final row is the new configuration on 200 images.

| Configuration | Images | Det F1@0.30 | Det F1@0.50 | mAP@0.30 | mAP@0.50 | Class acc |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (no TTA, thr40) | 197 | 0.9574 | 0.9388 | 0.8072 | 0.7818 | 0.8968 |
| TTA only (197, no fallback) | 197 | 0.9595 | 0.9409 | - | - | 0.9014 |
| **Final (TTA + fallback, thr40)** | **200** | **0.9608** | **0.9423** | **0.8225** | **0.7951** | **0.9018** |

Final per-class @IoU 0.30 (class-aware):

| Class | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 224 | 197 | 43 | 27 | 0.8208 | 0.8795 | 0.8491 |
| Short | 176 | 162 | 38 | 14 | 0.8100 | 0.9205 | 0.8617 |
| Mousebite | 222 | 173 | 30 | 49 | 0.8522 | 0.7793 | 0.8141 |
| Spur | 179 | 142 | 34 | 37 | 0.8068 | 0.7933 | 0.8000 |
| Copper | 169 | 151 | 6 | 18 | 0.9618 | 0.8935 | 0.9264 |
| Pin-hole | 215 | 204 | 10 | 11 | 0.9533 | 0.9488 | 0.9510 |

TTA is the only change that improves Open without moving the error to Mousebite:
Open F1 0.835 -> 0.851 on the 197-image comparison; matched-box accuracy
0.8968 -> 0.9014.

## 4. Group-test diagnostic results

Group-test is reused, not an independent holdout. TTA changes only
classification/acceptance, not boxes; the candidate set is the prior validated
thr40 set (2861 candidates).

| Metric | Previous fix | TTA-only | Delta |
|---|---:|---:|---:|
| Detection F1@0.30 | 0.9276 | 0.9284 | +0.0008 |
| Detection F1@0.50 | 0.8905 | 0.8916 | +0.0011 |
| mAP@0.30 | 0.8740 | 0.8793 | +0.0053 |
| mAP@0.50 | 0.8248 | 0.8303 | +0.0055 |
| mAP@[0.50:0.95] | 0.3898 | 0.3918 | +0.0020 |
| Class acc@0.30 | 0.9437 | 0.9456 | +0.0019 |
| CLASSIFIED_WRONG | 114 | 110 | -4 |
| CORRECT | 1911 | 1912 | +1 |

Per-class @IoU 0.30:

| Class | Previous F1 | TTA F1 | Delta |
|---|---:|---:|---:|
| Open | 0.8564 | 0.8543 | -0.0021 |
| Short | 0.8166 | 0.8184 | +0.0018 |
| Mousebite | 0.8623 | 0.8604 | -0.0019 |
| Spur | 0.8405 | 0.8612 | +0.0207 |
| Copper | 0.9875 | 0.9875 | 0.0000 |
| Pin-hole | 0.9040 | 0.9001 | -0.0039 |

Interpretation: TTA is effectively neutral-to-positive on the diagnostic set and
clearly positive on validation. Open and Pin-hole move slightly down, Spur
improves; overall detection, mAP and matched-box accuracy improve.

### Rejected combined configuration (thr30 + TTA)

For completeness, the validation-best threshold 30 + TTA was also run on
group-test and rejected:

| Metric | Previous fix | thr30 + TTA |
|---|---:|---:|
| Detection F1@0.30 | 0.9276 | 0.9220 |
| Detection F1@0.50 | 0.8905 | 0.8901 |
| Short F1@0.30 | 0.8166 | 0.8052 |
| Open F1@0.30 | 0.8564 | 0.8554 |
| Class acc@0.30 | 0.9437 | 0.9446 |

The loss is driven by +23 FP (Pin-hole +17) and -3 TP. This is why the default
pipeline keeps threshold 40.

## 5. SURF fallback

Three validation images failed SURF. They are near-blank/low-texture:
unregistered MAD 0.22-0.62 gray levels, SSIM 0.992-0.998; one template has only 3
SURF keypoints even at a relaxed detector threshold. ECC translation moves them
only 0.6-3.5 px.

Fallback rule: on SURF failure, if resized mean absolute difference <= 2.0, use
the identity homography and mark the metrics with `Identity Fallback: true` and
the measured MAD. Otherwise re-raise the original failure.

Result: validation SURF coverage 197/200 -> 200/200; a direct detector check
recovers 4/5 GT at IoU 0.30. Group-test was already 332/332, so the fallback is
dormant there.

## 6. Runtime (CPU)

| Stage | Val (200 imgs) | Group-test (332 imgs) |
|---|---:|---:|
| SURF | 4.3 s (only 3 new; full run ~6.7 min) | 405.3 s (existing outputs) |
| Morphology | ~12 s | 29.9 s |
| Candidate crops | ~2 s | 8.6 s |
| CNN integration (D8) | 65.9 s | 164.5 s |
| Total hybrid (excl. SURF) | ~80 s | ~203 s |

D8 TTA is 8 forward passes per crop; identity inference was ~12-40 s on the same
sets. The extra cost is acceptable for the measured gains.

## 7. Reproduction

```powershell
# Validation morphology (threshold 40) and candidates
python src/evaluate_morph.py --surf-dir outputs/experiments/hybrid_fix/val/surf `
  --manifest trainval_manifest.csv --threshold binary --diff-threshold 40 `
  --min-area 40 --max-area 8000 --min-aspect 0.15 --max-aspect 6.0 `
  --open-k 3 --close-k 5 --dilate-k 3 --kernel-shape ellipse `
  --morph-method default --valid-erode 3 --diff-tolerance 2 --min-score 0.25 `
  --min-thickness 1.5 --classifier topo --iou 0.3 --save-maps 0 --save-vis 0 `
  --output outputs/experiments/hybrid_fix/val/morph_thr40

python src/generate_morph_candidates.py `
  --detections outputs/experiments/hybrid_fix/val/morph_thr40/detections.json `
  --test-manifest trainval_manifest.csv `
  --output-dir outputs/experiments/hybrid_fix/val/cand_thr40_200 `
  --pad-fraction 0.20 --expand-factor 1.6 --min-pad 3 --inclusive-end

python src/integrate_cnn.py `
  --candidates outputs/experiments/hybrid_fix/val/cand_thr40_200/candidates.csv `
  --output-dir outputs/experiments/hybrid_fix/val/hybrid_thr40_tta `
  --confidence-threshold 0.35 --fusion-config configs/hybrid_fusion_val.json `
  --tta d8 --no-visualizations

python src/evaluate_hybrid.py --split val --manifest trainval_manifest.csv `
  --surf-dir outputs/experiments/hybrid_fix/val/surf `
  --morph-dir outputs/experiments/hybrid_fix/val/morph_thr40 `
  --hybrid-dir outputs/experiments/hybrid_fix/val/hybrid_thr40_tta `
  --report outputs/experiments/hybrid_fix/val/report_final.md

# Group-test final diagnostic (TTA only, prior thr40 candidates)
python src/integrate_cnn.py `
  --candidates outputs/experiments/hybrid_fix/test/cand_exp16/candidates.csv `
  --output-dir outputs/experiments/hybrid_fix/group_test_fix2/hybrid_tta_only `
  --confidence-threshold 0.35 --fusion-config configs/hybrid_fusion_val.json `
  --tta d8 --no-visualizations

python src/evaluate_hybrid.py --split group_test --manifest test_manifest.csv `
  --surf-dir outputs/surf_group_test `
  --morph-dir outputs/experiments/hybrid_fix/test/morph `
  --hybrid-dir outputs/experiments/hybrid_fix/group_test_fix2/hybrid_tta_only `
  --report outputs/experiments/hybrid_fix/group_test_fix2/report_tta_only.md
```

## 8. Verification

- `python -m py_compile src/integrate_cnn.py src/surf_registration.py src/run_morph_group_test.py src/evaluate_hybrid.py`: OK
- `python -m pytest tests/test_hybrid_fix.py -q`: 11 passed
- Checkpoint SHA256 unchanged: `cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864`
- Validation coverage: SURF 200/200, morphology 200/200, hybrid 200/200
- Group-test coverage: SURF 332/332, morphology 332/332, hybrid 332/332

## 9. Limitations

- Group-test is a reused diagnostic set, not an independent holdout.
- The remaining 110 classification errors are dominated by Open/Mousebite
  confusion; solving them needs better features or candidate-crop training, not
  another decision threshold.
- The remaining 56 NO_CANDIDATE GT need a better proposal/segmentation stage;
  threshold and shape-filter relaxation trade recall for precision.
- D8 TTA adds 8x CNN inference cost.
