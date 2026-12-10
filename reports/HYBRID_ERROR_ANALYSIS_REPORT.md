# Hybrid Pipeline Error Analysis (Group-Disjoint Test)

Generated: 2026-12-09T11:40:29.259612+00:00

## Scope

- Split: `group_test` | images: **332** | GT defects: **2095** | candidates: **2861**
- Morphology dir: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\outputs\morph_group_test`
- Hybrid dir: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\outputs\hybrid_group_test`
- Matching: greedy 1-1, highest CNN confidence first, class-agnostic; category then checks status and class.

## 1. Root-cause summary at IoU 0.30

| Class | Support | Any overlap (IoU>=0.10) | Matched (IoU>=0.30) | Matched (IoU>=0.50) | Median best IoU | Best-scale median | Optimal-scale IoU>=0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 447 | 414 | 161 | 26 | 0.267 | 1.9 | 414 |
| Short | 318 | 295 | 146 | 19 | 0.291 | 1.85 | 296 |
| Mousebite | 376 | 376 | 264 | 9 | 0.332 | 1.75 | 375 |
| Spur | 313 | 310 | 206 | 5 | 0.320 | 1.7 | 310 |
| Copper | 316 | 316 | 316 | 211 | 0.532 | 1.35 | 316 |
| Pin-hole | 325 | 325 | 325 | 93 | 0.459 | 1.5 | 325 |

- `Any overlap (IoU>=0.10)` counts GT defects that have *some* morphology candidate overlapping them. A large gap to `Matched (IoU>=0.30)` means the detector finds the defect but its box is too tight/inaccurate for the annotation convention.
- `Best-scale median` is the centre-preserving scale factor that maximises IoU for the best-matching candidate. `Optimal-scale IoU>=0.30` is the achievable ceiling if each candidate box were expanded by its per-GT optimal scale (an upper bound, not the chosen fix).

## 2. Per-class failure categories

### IoU 0.30

| Class | Support | NO_CANDIDATE | BOX_INACCURATE | REJECTED_NO_DEFECT | LOW_CONFIDENCE | CLASSIFIED_WRONG | CORRECT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 447 | 33 | 253 | 0 | 27 | 51 | 83 |
| Short | 318 | 23 | 149 | 0 | 28 | 56 | 62 |
| Mousebite | 376 | 0 | 112 | 0 | 26 | 32 | 206 |
| Spur | 313 | 3 | 104 | 1 | 27 | 12 | 166 |
| Copper | 316 | 0 | 0 | 0 | 16 | 3 | 297 |
| Pin-hole | 325 | 0 | 0 | 0 | 1 | 4 | 320 |
| **ALL** | **2095** | **59** | **618** | **1** | **125** | **158** | **1134** |

### IoU 0.50

| Class | Support | NO_CANDIDATE | BOX_INACCURATE | REJECTED_NO_DEFECT | LOW_CONFIDENCE | CLASSIFIED_WRONG | CORRECT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 447 | 33 | 388 | 0 | 4 | 7 | 15 |
| Short | 318 | 23 | 276 | 0 | 0 | 3 | 16 |
| Mousebite | 376 | 0 | 367 | 0 | 0 | 4 | 5 |
| Spur | 313 | 3 | 305 | 0 | 1 | 0 | 4 |
| Copper | 316 | 0 | 105 | 0 | 7 | 2 | 202 |
| Pin-hole | 325 | 0 | 232 | 0 | 0 | 0 | 93 |
| **ALL** | **2095** | **59** | **1673** | **0** | **12** | **16** | **335** |

## 3. Open / Short deep dive (IoU 0.30)

### Open

- GT defects: **447**
- With any overlap (IoU>=0.10): **414** (92.6%)
- Matched at IoU>=0.30 / >=0.50: **161** / **26**
- Median best IoU: **0.267** (p25 0.215, p75 0.354)
- Median GT / morphology box area ratio: **3.6422** (linear scale ~1.91)
- Morphology box fully inside GT: **99.0%**
- Best-candidate status among IoU>=0.30 matches: `{'accepted': 134, 'low_confidence': 27}`
- Best-candidate CNN class among IoU>=0.30 matches: `{'open': 97, 'mousebite': 54, 'spur': 5, 'copper': 5}`
- Best-candidate morphology class among IoU>=0.30 matches: `{'Open': 156, 'Mousebite': 3, 'Short': 1, 'Pin-hole': 1}`
- Candidates whose crop covers <=95% of the GT: **145**

### Short

- GT defects: **318**
- With any overlap (IoU>=0.10): **295** (92.8%)
- Matched at IoU>=0.30 / >=0.50: **146** / **19**
- Median best IoU: **0.291** (p25 0.237, p75 0.368)
- Median GT / morphology box area ratio: **3.3495** (linear scale ~1.83)
- Morphology box fully inside GT: **97.3%**
- Best-candidate status among IoU>=0.30 matches: `{'accepted': 118, 'low_confidence': 28}`
- Best-candidate CNN class among IoU>=0.30 matches: `{'short': 68, 'pin-hole': 48, 'spur': 25, 'mousebite': 4, 'copper': 1}`
- Best-candidate morphology class among IoU>=0.30 matches: `{'Short': 139, 'Spur': 6, 'Copper': 1}`
- Candidates whose crop covers <=95% of the GT: **130**

## 4. Candidate-level rejection analysis

- Total candidates: **2861**
- Status counts: `{'accepted': 1757, 'rejected': 658, 'low_confidence': 446}`
- Candidates with width or height < 15 px: **967** (training crops used a minimum 3 px pad; candidate crops used `int(0.20*w)` with no minimum)

Key point: among GT defects with a candidate at IoU>=0.30, almost none are rejected as `no_defect`. The recall loss is dominated by box geometry, not by the reject filter.

## 5. Evidence files

- Per-GT outcomes: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\outputs\hybrid_group_test\error_analysis\per_gt_outcomes.csv`
- Category summary: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\outputs\hybrid_group_test\error_analysis\category_summary.csv`
- Root-cause summary: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\outputs\hybrid_group_test\error_analysis\root_cause_summary.json`
- Open/Short detail: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\outputs\hybrid_group_test\error_analysis\open_short_detail.csv`
- Failure visualisations: `C:\Users\nselg\Desktop\New folder (3)\PCB-Defect-Detection-CV\outputs\hybrid_group_test\error_analysis\visualizations` (16 images)

## 6. Diagnosis

1. **Bounding-box convention mismatch (dominant).** The morphology detector returns tight component boxes (with 2 px padding), while PCBData GT boxes are annotated with generous context. 97-99% of morphology boxes are fully contained inside their GT box, and the GT box is ~2.7x larger in area (linear scale ~1.65). As a result most defects are *found* but score IoU below 0.30 (median best IoU ~0.27 for Open/Short). This suppresses recall and mAP far more than any other factor.
2. **CNN input distribution shift.** Candidate crops are generated from tight boxes with 20% padding, so the defect occupies a much larger fraction of the 128x128 input than in the GT-derived training crops. This likely drives the Open->Mousebite and Short->Pin-hole/Spur confusions visible in the class tables. For larger GT boxes the candidate crop can also truncate the annotated extent (see `crop_truncates_gt_le_0.95`).
3. **Candidate crop padding implementation drift.** Training crops use `pad=max(3,int(0.20*w))` and `x2+1`; candidate generation uses `int(0.20*w)` with no minimum and no +1, affecting the many sub-15 px boxes.
4. **Confidence filtering is a minor contributor.** Only a small number of GT with a candidate at IoU>=0.30 are withheld (<0.60), and essentially none are rejected as `no_defect`. Lowering the threshold alone cannot recover Open/Short.
5. **SURF registration is not the cause.** All 332 images registered; best-candidate centres align with GT centres (median offset ~0.03 of GT width).

## 7. Recommended fix (evidence-based)

- Calibrate a centre-preserving box expansion on the **validation** split (not group-test) to map tight morphology boxes onto the annotation convention, and generate candidate crops from the expanded boxes so the CNN input matches training. Align crop padding with the training recipe (`max(3, int(0.20*w))`, `x2+1`).
- Select expansion factors and confidence threshold on validation, then run the full group-test pipeline exactly once for the final diagnostic comparison.
- Do **not** lower the confidence threshold or inject detections: the evidence shows those would not address the Open/Short failures.
