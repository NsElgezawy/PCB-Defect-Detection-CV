# Hybrid Residual Error Analysis

Scope: PCB-Defect-Detection-CV hybrid pipeline (SURF registration -> morphology
candidates -> CNN classification -> fusion/decision).
Selection split: validation only. Group-test is a reused diagnostic set.

## 1. Data and evaluation conventions

| Split | Images | GT defects | Notes |
|---|---:|---:|---|
| val | 200 | 1185 | groups 44000, 50600, 77000 |
| group_test | 332 | 2095 | groups 12000, 12100, 12300, 90100 |

- Detection metrics are class-agnostic: a box matched to any GT class at the IoU
  threshold counts as TP.
- Per-class tables and mAP are class-aware. They are not the same metric and can
  move in opposite directions.
- There is **no independent group-disjoint holdout**. `test_manifest.csv` has 500
  ids; the 168 ids not in group_test belong to train/val groups. Group-test is a
  reused diagnostic set.
- Validation baseline in this document is the previously delivered configuration
  (threshold 40, no TTA, expansion 1.6, fusion enabled, confidence 0.35) on 197
  images, because 3 images failed SURF. The new SURF fallback brings val coverage
  to 200/200; final numbers use 200 images.

## 2. Residual error budget (group-test, final TTA configuration)

IoU 0.30 GT outcomes (2095 GT): CORRECT 1912, CLASSIFIED_WRONG 110,
NO_CANDIDATE 56, BOX_INACCURATE 10, REJECTED_NO_DEFECT 5, LOW_CONFIDENCE 2.

IoU 0.50: CORRECT 1843, CLASSIFIED_WRONG 99, NO_CANDIDATE 56,
BOX_INACCURATE 91, REJECTED_NO_DEFECT 5, LOW_CONFIDENCE 1.

So the residual is dominated by classification (110) and missing candidates (56),
not localization (10 at the native IoU 0.30).

## 3. Open -> Mousebite classification error

Validation GT=Open best-candidate labels before fusion: open 183, mousebite 22,
spur 4, copper 3, no_defect 3, short 2, pin-hole 1. Morphology labelled 210 of
these Open.

- 22 Open GT have morphology=open but CNN=mousebite. 77 Mousebite GT have the
  same morphology=open + CNN=mousebite pattern. A blanket "morphology wins" rule
  therefore destroys Mousebite.
- Margin sweep (validation, identity inference) on `p_open >= margin * p_mousebite`:
  - margin 0.0: Open TP 211, FP 125, F1 0.754
  - margin 0.3: Open F1 0.838 (TP 199, FP 52, FN 25)
  - margin 0.6: Open F1 0.835 (TP 193, FP 45, FN 31)
  Detection F1 is unchanged by the margin because detection is class-agnostic.
- Re-sweeping margin with D8 TTA and threshold 30 confirmed 0.6 is still the best
  Open F1 and overall class accuracy among 0.0-0.8. Short overrides must keep both
  pin-hole and spur: Short F1 0.8649 with both vs 0.8555 pin-hole-only, 0.7628
  spur-only, 0.7443 none.
- TTA (dihedral D8 probability averaging) is the only tested lever that improves
  this confusion without collateral damage. On validation (197 images) it raises
  matched-box class accuracy 0.8968 -> 0.9014 and Open F1 0.835 -> 0.851. On
  group-test it reduces CLASSIFIED_WRONG 114 -> 110 and CORRECT 1911 -> 1912.

Conclusion: the remaining Open/Mousebite confusion is a CNN representation
problem on tight, low-context candidate crops. Threshold/margin rules cannot fix
it without moving the error to Mousebite.

## 4. Short precision / false positives

Short GT candidate CNN labels (validation): short 115, pin-hole 33, spur 13,
open 2, no_defect 2 (165 matched, ~11 no-candidate). Fusion intentionally maps
pin-hole and spur morphology candidates to Short, raising recall to ~0.92.

Baseline Short FP sources (validation): 9 morph=short/CNN=spur on GT Spur,
7 morph=spur/CNN=short on GT Spur, 6 morph=short/CNN=pin-hole with no overlap,
3 morph=open/CNN=short on GT Pin-hole, 3 morph=mousebite/CNN=short with no overlap.

The current fusion rule (pin-hole + spur -> Short) is the best of the tested
subsets. TTA slightly improves group-test Short F1 (0.8166 -> 0.8184) and
validation Short F1 (0.854 -> 0.862 with 200 images). Further Short precision is
limited by genuine overlap between Short, Spur and Pin-hole appearance.

## 5. No-candidate GT (validation, processed images)

18 GT in processed images have best candidate IoU < 0.05 (4 Open, 8 Short,
3 Spur, 1 Copper, 1 Mousebite, 1 Pin-hole). Root causes, per GT:

| Cause | Count | Examples |
|---|---:|---|
| Aspect-ratio filter (max 6.0) | 6 | 44000087 copper ratio 7.94; 50600001 short 9.2; 44000093 short 6.5 |
| Below binary threshold 40 (diff max 4-34) | 7 | 50600019 short diff_max 5; 50600033 short 7/8; 77000094 open 4 |
| Small area (<40 px) or thickness (<1.5 px) | 4 | 44000107 spur areas 18-36; 50600021 short 18; 77000081 open 29/13 |
| Merged into one large component (area 3875) | 1 | 50600015 pin-hole |

Experiments (validation):

- Raising `max_aspect` 6 -> 8/10 recovers only 3 GT at IoU 0.30 and adds 28-45
  FPs; F1 falls from 0.7664 to 0.7593/0.7542 (morphology-only, unexpanded boxes).
  Rejected.
- Lowering `min_area` to 20 and `min_thickness` to 1.0 adds FPs and lowers
  morphology F1. Rejected.
- Lowering the binary threshold 40 -> 30 improves morphology-only F1
  (0.7664 -> 0.8020) and end-to-end validation, but on the group-test diagnostic
  it lowers detection F1@0.30 (0.9276 -> 0.9220) and Short F1 (0.8166 -> 0.8052),
  driven by +23 FP (notably Pin-hole +17). Rejected for the default pipeline;
  documented as a validation-only trade-off.
- Thresholds 20 and below improve validation morphology F1 further but collapse
  strict-IoU box quality (det5 0.9388 -> ~0.80 at threshold 3) and classification
  accuracy. Rejected.

Conclusion: the remaining no-candidate GT is a detector sensitivity/shape-filter
limit. Recovering it without a precision loss needs a different candidate model
(e.g., learned segmentation/proposal), not a global threshold relaxation.

## 6. Box localization

Group-test GT outcomes at IoU 0.50 include 91 BOX_INACCURATE, but only 10 at IoU
0.30. Validation expansion sweep previously showed 1.6 is the strict-IoU peak;
expansion >1.6 regressed validation F1@0.50. Val GT/morph area ratios imply optimal
linear scales ~1.14-1.19 on expanded boxes, so 1.6 is already conservative.
No further expansion change is justified.

## 7. SURF failures (validation)

Three validation images failed feature registration:

- `77000026`: "Not enough feature matches." Template has only 3 SURF keypoints
  even at threshold 0.01 / max_points 8000.
- `77000053`, `77000080`: "RANSAC failed: Not enough valid inliers."

The images are near-blank/low-texture. Evidence:

| Image | Mean abs diff (unregistered) | NCC | SSIM | Keypoints (template) |
|---|---:|---:|---:|---:|
| 77000026 | 0.39 | 0.817 | 0.995 | 3 |
| 77000053 | 0.22 | 0.456 | 0.998 | very few |
| 77000080 | 0.62 | 0.765 | 0.992 | very few |

ECC translation only moves them 0.6-3.5 px and cannot create texture. Forcing a
feature transform from 2-3 matches would be worse than identity. Because the
unregistered pair already agrees within <1 gray level, identity is the correct
alignment.

Fallback adopted: if SURF raises and the resized pair's mean absolute difference
is <= 2.0 gray levels, use the identity homography with a full valid mask. This
recovers 4/5 GT at IoU 0.30 in a direct detector check; validation coverage becomes
200/200. Pairs above the gate still fail honestly.

## 8. What this means

1. Keep expansion 1.6, fusion margin 0.6, and both Short override sources.
2. Adopt D8 TTA: consistent small gains on validation and group-test; no box or
   candidate changes.
3. Keep binary threshold 40 in the default pipeline; threshold 30 is a
   validation-only trade-off that regressed the group-test diagnostic.
4. Add the gated identity fallback for near-identical low-texture pairs.
5. Do not expect threshold/shape-filter tweaks to recover the remaining 56
   no-candidate GT without precision loss. The next real step is a better
   proposal/segmentation stage or CNN fine-tuning on morphology candidate crops.
