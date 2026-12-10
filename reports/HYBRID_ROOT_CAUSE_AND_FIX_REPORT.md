# Hybrid Open/Short Recall: Root Cause and Fix Report

Generated: 2026-12-09
Branch: `fix/hybrid-open-short-recall`
Scope: `SURF -> Morphology -> Candidate Crops -> CNN -> Final Detections`

## 1. Executive summary

The poor Open/Short recall was **not a missed-detection problem**. The morphology
detector found the defects, but its boxes are tight component boxes while PCBData
ground truth uses generously padded annotation boxes. Most Open/Short defects were
therefore *found but scored below IoU 0.30*, and the tight crops also shifted the CNN
input distribution away from its GT-crop training data.

The fix is a validation-selected, centre-preserving **1.6x box expansion** with
training-consistent crop padding, plus a small validation-selected classifier fusion
and confidence threshold. The CNN checkpoint was **not** retrained or modified.

Group-test (332 images, 2095 GT), before vs after:

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| Detection F1 @IoU0.30 | 0.6708 | **0.9276** | **+25.7 pp** |
| Detection F1 @IoU0.50 | 0.1822 | **0.8905** | **+70.8 pp** |
| mAP@0.30 | 0.4978 | **0.8740** | **+37.6 pp** |
| mAP@0.50 | 0.1140 | **0.8248** | **+71.1 pp** |
| mAP@[0.50:0.95] | 0.0167 | **0.3898** | **+37.3 pp** |
| Matched class accuracy @0.30 | 0.8777 | **0.9437** | **+6.6 pp** |

Per-class Open/Short @IoU0.30:

| Class | Before P/R/F1 | After P/R/F1 |
|---|---|---|
| Open | 0.580 / 0.186 / 0.281 | **0.939 / 0.787 / 0.856** |
| Short | 0.795 / 0.195 / 0.313 | **0.750 / 0.896 / 0.817** |

The remaining bottleneck is now **classification** (especially Open -> Mousebite)
and the morphology detector's no-candidate ceiling, not box geometry.

## 2. What was wrong

### 2.1 Dominant root cause: annotated-box convention mismatch

Evidence from the baseline group-test error analysis
(`reports/HYBRID_ERROR_ANALYSIS_REPORT.md`):

- `BOX_INACCURATE` = **618 / 2095** GT at IoU 0.30 (defect detected, box too tight).
- 97-99% of morphology boxes are fully contained inside their GT box.
- Median GT/morphology box **area ratio 2.74** (linear scale ~1.65);
  Open 3.64 (~1.91), Short 3.35 (~1.83).
- Median best IoU: Open **0.27**, Short **0.29**.
- Per-GT optimal centre-preserving scaling lifts IoU>=0.30 to ~99.9% and
  IoU>=0.50 to 96-99% (an upper bound, not the chosen fix).
- SURF registered **332/332** images; best-candidate centres align with GT centres
  (median offset ~0.03 GT width). Registration is not the cause.

### 2.2 Secondary cause: CNN input distribution shift

- Baseline crops came from tight morphology boxes with `pad=int(0.20*w)`, no minimum
  padding and no inclusive end.
- Training crops came from GT boxes with `pad=max(3, int(0.20*w))` and `x2+1`.
- On validation, class-agnostic matched classification accuracy on candidates was:
  Open CNN **0.839** vs morphology **0.963**; Short CNN **0.697** vs morphology **1.000**.
- Dominant confusions: Open -> Mousebite and Short -> Pin-hole/Spur.
- 967 / 2861 group-test candidate boxes had width or height < 15 px. After expansion
  + min padding this fell to **26 / 2861**.

### 2.3 Minor cause: confidence filtering

At matched boxes, the baseline withheld 125 GT as low-confidence (`<0.60`) and rejected
1 as `no_defect`. Lowering the threshold alone was not sufficient; the geometry fix is
the dominant lever.

## 3. What was changed

All parameters were selected on the **validation split**, never tuned on group-test.

1. **Centre-preserving box expansion 1.6x** before crop generation
   (`src/generate_morph_candidates.py`):
   - `--expand-factor 1.6` (default remains 1.0 for legacy behaviour)
   - `--min-pad 3` and `--inclusive-end` to match the training crop recipe
   - expansion is clipped to image bounds; `orig_bbox_*` and `expand_factor` are recorded
   - validation sweep over 1.0-2.1: F1@0.30 plateaus from 1.3, while F1@0.50 peaks at
     **1.6** (0.779), so 1.6 was selected for the strict-IoU operating point.
2. **Validation-selected confidence threshold 0.35** (was 0.60).
3. **Conservative morphology specialist fusion**
   (`configs/hybrid_fusion_val.json`), applied only when configured:
   - if morphology says **Short** and CNN says Pin-hole/Spur, override to Short
   - if morphology says **Open** and CNN says Spur/Copper, override to Open
   - if morphology says **Open** and CNN says Mousebite, override only when
     `p_open >= 0.6 * p_mousebite` (morphology also fires Open on many Mousebite boxes)
   - rationale: on matched validation boxes morphology is much stronger on Short
     (1.000 vs 0.697) and Open (0.963 vs 0.839), while CNN is stronger on Mousebite,
     Pin-hole and Copper; the rules only override known confusion pairs.
4. **Evaluation/reporting support** for fused final classes and split-agnostic runs.
   Defaults without the new flags reproduce legacy pure-CNN behaviour.

The CNN checkpoint is read-only and unchanged:
`outputs/cnn/best_model.pth`, epoch 20,
SHA256 `cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864`.

## 4. Validation evidence (selection split)

Validation: 200 manifest IDs, 197 processed (3 SURF failures), 1185 GT, 1286 candidates.

| Configuration | F1@0.30 | F1@0.50 | mAP@0.30 | mAP@0.50 | Class acc |
|---|---:|---:|---:|---:|---:|
| Baseline hybrid (tight boxes, t=0.60) | 0.7574 | 0.2228 | 0.5108 | 0.1371 | 0.8422 |
| Expansion 1.6 + padding (no fusion, t=0.60) | 0.9270 | 0.9112 | 0.7450 | 0.7316 | 0.8824 |
| **Final: expansion + fusion + t=0.35** | **0.9574** | **0.9388** | **0.8072** | **0.7818** | **0.8968** |

Final validation per-class @IoU0.30:

| Class | TP | FP | FN | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Open | 193 | 45 | 31 | 0.811 | 0.862 | 0.835 |
| Short | 161 | 40 | 15 | 0.801 | 0.915 | 0.854 |
| Mousebite | 174 | 34 | 48 | 0.837 | 0.784 | 0.809 |
| Spur | 137 | 36 | 42 | 0.792 | 0.765 | 0.778 |
| Copper | 147 | 3 | 22 | 0.980 | 0.870 | 0.922 |
| Pin-hole | 205 | 9 | 10 | 0.958 | 0.953 | 0.956 |

The small Spur regression (F1 0.792 -> 0.778 vs expansion-only) is the cost of the
Short/Open specialist rules; it was accepted because Open/Short recall is the objective
and the net class-aware F1 improved.

## 5. Group-test results (final diagnostic run)

Group-test: 332/332 images processed, 2095 GT, 2861 candidates, full coverage.
This split was already used for error analysis; it is a diagnostic set, not an
independent holdout (see limitations).

### 5.1 Detection, class-agnostic

| IoU | Before P | Before R | Before F1 | After P | After R | After F1 | Delta F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.7353 | 0.6167 | 0.6708 | 0.8917 | 0.9666 | **0.9276** | +25.7 pp |
| 0.50 | 0.1998 | 0.1675 | 0.1822 | 0.8560 | 0.9279 | **0.8905** | +70.8 pp |

mAP: @0.30 0.4978 -> **0.8740**; @0.50 0.1140 -> **0.8248**;
@[0.50:0.95] 0.0167 -> **0.3898**.

Ablation within the final run (`cnn_on_candidates` = expanded boxes, raw CNN argmax,
no confidence filtering/rejection): F1@0.30 0.8188, F1@0.50 0.7861, class acc 0.8832.
This isolates the box/crop fix; the final hybrid adds rejection and specialist fusion.

### 5.2 Per-class, class-aware

IoU 0.30:

| Class | Support | Before P/R/F1 | After P/R/F1 | Delta F1 |
|---|---:|---|---|---:|
| Open | 447 | 0.580 / 0.186 / 0.281 | 0.939 / 0.787 / 0.856 | +57.5 pp |
| Short | 318 | 0.795 / 0.195 / 0.313 | 0.750 / 0.896 / 0.817 | +50.3 pp |
| Mousebite | 376 | 0.502 / 0.548 / 0.524 | 0.835 / 0.891 / 0.862 | +33.8 pp |
| Spur | 313 | 0.557 / 0.530 / 0.543 | 0.743 / 0.968 / 0.840 | +29.7 pp |
| Copper | 316 | 0.887 / 0.940 / 0.912 | 0.975 / 1.000 / 0.988 | +7.5 pp |
| Pin-hole | 325 | 0.649 / 0.985 / 0.782 | 0.836 / 0.985 / 0.904 | +12.2 pp |

IoU 0.50:

| Class | Before P/R/F1 | After P/R/F1 | Delta F1 |
|---|---|---:|
| Open | 0.105 / 0.034 / 0.051 | 0.843 / 0.707 / 0.769 | +71.8 pp |
| Short | 0.205 / 0.050 / 0.081 | 0.679 / 0.811 / 0.739 | +65.8 pp |
| Mousebite | 0.012 / 0.013 / 0.013 | 0.825 / 0.880 / 0.852 | +83.9 pp |
| Spur | 0.013 / 0.013 / 0.013 | 0.738 / 0.962 / 0.835 | +82.2 pp |
| Copper | 0.603 / 0.639 / 0.621 | 0.975 / 1.000 / 0.988 | +36.7 pp |
| Pin-hole | 0.189 / 0.286 / 0.227 | 0.836 / 0.985 / 0.904 | +67.7 pp |

### 5.3 Error categories (per GT, IoU 0.30)

| Category | Before | After | Delta |
|---|---:|---:|---:|
| NO_CANDIDATE | 59 | 56 | -3 |
| BOX_INACCURATE | 618 | 10 | **-608** |
| REJECTED_NO_DEFECT | 1 | 3 | +2 |
| LOW_CONFIDENCE | 125 | 1 | -124 |
| CLASSIFIED_WRONG | 158 | 114 | -44 |
| CORRECT | 1134 | 1911 | **+777** |

At IoU 0.50: NO_CANDIDATE 59 -> 56; BOX_INACCURATE 1673 -> 91;
REJECTED 0 -> 3; LOW_CONFIDENCE 12 -> 1; CLASSIFIED_WRONG 16 -> 102;
CORRECT 335 -> **1842**. The wrong-class count rises at 0.50 because boxes now match,
exposing classification errors that were previously hidden by IoU failures.

### 5.4 Candidate and integration counts

| Quantity | Before | After |
|---|---:|---:|
| Candidates / images | 2861 / 332 | 2861 / 332 |
| Accepted | 1757 | 2271 |
| Rejected (`no_defect`) | 658 | 566 |
| Low confidence | 446 | 24 |
| Accepted Open | 143 | 375 |
| Accepted Short | 78 | 380 |
| Candidate boxes with w or h < 15 px | 967 | 26 |
| CNN inference time | 48.46 s | 43.08 s |
| Integration total | 55.22 s | 45.19 s |

Fusion overrides applied on group-test: Short specialist 116, Open margin 10,
Open specialist 15. SURF (~405 s) still dominates end-to-end runtime.

## 6. Experiments kept and rejected

Kept (selected on validation):

- 1.6x centre-preserving expansion + `min_pad=3` + inclusive crop end.
- Confidence threshold 0.35.
- Conservative Short/Open morphology specialist fusion.

Rejected / not applied:

- **Retraining the CNN**: not needed to establish the box root cause; checkpoint was
  protected and unchanged.
- **Per-class morphology override for every class**: morphology is worse than CNN on
  Mousebite/Pin-hole; forcing morphology Open would flip 99 Mousebite GT on validation.
- **Expansion beyond 1.6**: validation F1@0.50 decreases after 1.6; validation F1@0.30
  is flat from 1.3, so 1.6 is the strict-IoU optimum.
- **Lower threshold alone**: improves a few points but does not address geometry;
  only retained as a secondary lever after the box fix.
- **TTA (rotations/flips)**: not retained; no validation evidence it was needed and it
  would add compute without addressing the identified causes.

## 7. Limitations and threats to validity

- Group-test was previously used for error analysis; the final run is a **diagnostic**
  measurement, not an independent holdout. An independent, group-disjoint test set is
  still required for an unbiased final estimate.
- Annotation geometry differs between splits: validation GT boxes are larger
  (Open ~43x46, area ~1923) than group-test (Open ~36x32, area ~1160); per-GT optimal
  scale is ~1.90 (Open) / 1.85 (Short) on group-test vs ~1.65 on validation.
  The validation-selected 1.6 is therefore conservative for group-test; a different
  annotation convention may need recalibration.
- Residual errors are now classification-limited: 114 wrong classes at IoU 0.30,
  dominated by Open -> Mousebite (57). Short precision is 0.750 (95 FP) and Open recall
  is 0.787 (95 FN).
- 56 GT have no morphology candidate at all (33 Open, 20 Short); this is a detector
  recall ceiling, not something box expansion or classification can fix.
- 3 GT are rejected as `no_defect` and 1 is low-confidence.
- The fusion rules are deliberately conservative and configurable; running without
  `--fusion-config` reproduces pure-CNN behaviour. Defaults for all new flags preserve
  legacy behaviour.
- Timings are CPU-only; the checkpoint and test-time compute are unchanged apart from
  slightly larger crops.

## 8. Reproduction

```powershell
# 1. Expanded candidates (from the existing group-test morphology detections)
python src/generate_morph_candidates.py `
  --detections outputs/morph_group_test/detections.json `
  --test-manifest test_manifest.csv `
  --output-dir outputs/experiments/hybrid_fix/test/cand_exp16 `
  --expand-factor 1.6 --min-pad 3 --inclusive-end

# 2. CNN integration with validation-selected threshold + fusion
python src/integrate_cnn.py `
  --candidates outputs/experiments/hybrid_fix/test/cand_exp16/candidates.csv `
  --output-dir outputs/experiments/hybrid_fix/test/hybrid_expanded `
  --confidence-threshold 0.35 `
  --fusion-config configs/hybrid_fusion_val.json `
  --no-visualizations

# 3. Evaluation (morphology copy under experiments/ avoids overwriting baseline outputs)
python src/evaluate_hybrid.py --split group_test --manifest test_manifest.csv `
  --surf-dir outputs/surf_group_test `
  --morph-dir outputs/experiments/hybrid_fix/test/morph `
  --hybrid-dir outputs/experiments/hybrid_fix/test/hybrid_expanded `
  --report reports/HYBRID_GROUP_TEST_FIXED_EVALUATION.md `
  --cnn-eval-metrics outputs/cnn/test_metrics.json

# 4. Final error analysis
python src/analyze_hybrid_errors.py --split group_test --manifest test_manifest.csv `
  --morph-dir outputs/experiments/hybrid_fix/test/morph `
  --hybrid-dir outputs/experiments/hybrid_fix/test/hybrid_expanded `
  --output-dir outputs/experiments/hybrid_fix/test/error_analysis `
  --report reports/HYBRID_ERROR_ANALYSIS_AFTER_FIX.md

# 5. Regression tests
python -m pytest tests/test_hybrid_fix.py -q
```

## 9. Artifacts and rollback

Artifacts:

- Validation: `outputs/experiments/hybrid_fix/val/` (`morph`, `cand_base`, `cand_exp16`,
  `hybrid_base`, `hybrid_exp16`, `hybrid_exp16_fused`, `report_*.md`)
- Group-test: `outputs/experiments/hybrid_fix/test/` (`cand_exp16`, `morph` copy,
  `hybrid_expanded`, `error_analysis`)
- Reports: `reports/HYBRID_GROUP_TEST_FIXED_EVALUATION.md`,
  `reports/HYBRID_ERROR_ANALYSIS_AFTER_FIX.md`, baseline
  `reports/HYBRID_ERROR_ANALYSIS_REPORT.md` (unchanged)
- Config: `configs/hybrid_fusion_val.json`
- Tests: `tests/test_hybrid_fix.py`

Baseline outputs were not overwritten (`outputs/surf_group_test`,
`outputs/morph_group_test`, `outputs/hybrid_group_test`, `outputs/cnn` remain intact).
No `git reset --hard` or `git clean` was used.

Rollback snapshot: `outputs/experiments/hybrid_fix/rollback/`
(all original `src/*.py`, original reports, baseline metrics JSON).
To restore the original code:

```powershell
Copy-Item outputs/experiments/hybrid_fix/rollback/src/*.py src/ -Force
```

Because all new CLI defaults preserve legacy behaviour, the baseline can also be
reproduced with the current code by omitting `--expand-factor`, `--min-pad`,
`--inclusive-end`, `--fusion-config`, and using `--confidence-threshold 0.60`.

## 10. Next most important issue

Classification, not detection. At IoU 0.30 the remaining 114 class errors are dominated
by Open -> Mousebite (57), and Short has 95 false positives despite 0.896 recall. The
next evidence-based step is to improve the classifier on expanded, training-matched
crops (for example fine-tuning with the expanded-crop recipe, or a stronger classifier)
and to evaluate on an independent group-disjoint test set. Separately, 56 GT remain
without any morphology candidate, which requires improving the detector recall itself.
