# Hybrid Pipeline Error Analysis (Group-Disjoint Test)

Generated: 2026-12-10T00:18:05.634261+00:00

## Scope

- Split: `group_test` | images: **332** | GT defects: **2095** | candidates: **2861**
- Morphology dir: `outputs\experiments\hybrid_fix\test\morph`
- Hybrid dir: `outputs\experiments\hybrid_fix\test\hybrid_expanded`
- Matching: greedy 1-1, highest CNN confidence first, class-agnostic; category then checks status and class.

## 0. Fix status

- Candidate boxes in this run already incorporate the centre-preserving expansion (median best scale needed: **1.08**, i.e. close to 1.0). Open/Short still need ~1.15-1.20 because the validation-selected factor is conservative for group-test; residual errors are dominated by classification and the confidence/rejection policy, not by box geometry.

## 1. Root-cause summary at IoU 0.30

| Class | Support | Any overlap (IoU>=0.10) | Matched (IoU>=0.30) | Matched (IoU>=0.50) | Median best IoU | Best-scale median | Optimal-scale IoU>=0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 447 | 414 | 413 | 366 | 0.650 | 1.2 | 414 |
| Short | 318 | 298 | 292 | 265 | 0.662 | 1.15 | 295 |
| Mousebite | 376 | 376 | 373 | 368 | 0.769 | 1.1 | 373 |
| Spur | 313 | 310 | 310 | 308 | 0.739 | 1.05 | 310 |
| Copper | 316 | 316 | 316 | 316 | 0.738 | 0.85 | 316 |
| Pin-hole | 325 | 325 | 325 | 325 | 0.829 | 0.9 | 325 |

- `Any overlap (IoU>=0.10)` counts GT defects that have *some* candidate overlapping them. A large gap to `Matched (IoU>=0.30)` means the box is too tight/inaccurate for the annotation convention. When this gap is small and `Best-scale median` is ~1.0, the box fix is already applied in this run.
- `Best-scale median` is the centre-preserving scale factor that maximises IoU for the best-matching candidate. `Optimal-scale IoU>=0.30` is the achievable ceiling if each candidate box were expanded by its per-GT optimal scale (an upper bound, not the chosen fix).

## 2. Per-class failure categories

### IoU 0.30

| Class | Support | NO_CANDIDATE | BOX_INACCURATE | REJECTED_NO_DEFECT | LOW_CONFIDENCE | CLASSIFIED_WRONG | CORRECT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 447 | 33 | 1 | 1 | 1 | 59 | 352 |
| Short | 318 | 20 | 6 | 0 | 0 | 7 | 285 |
| Mousebite | 376 | 0 | 3 | 1 | 0 | 37 | 335 |
| Spur | 313 | 3 | 0 | 1 | 0 | 6 | 303 |
| Copper | 316 | 0 | 0 | 0 | 0 | 0 | 316 |
| Pin-hole | 325 | 0 | 0 | 0 | 0 | 5 | 320 |
| **ALL** | **2095** | **56** | **10** | **3** | **1** | **114** | **1911** |

### IoU 0.50

| Class | Support | NO_CANDIDATE | BOX_INACCURATE | REJECTED_NO_DEFECT | LOW_CONFIDENCE | CLASSIFIED_WRONG | CORRECT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 447 | 33 | 48 | 1 | 1 | 48 | 316 |
| Short | 318 | 20 | 33 | 0 | 0 | 7 | 258 |
| Mousebite | 376 | 0 | 8 | 1 | 0 | 36 | 331 |
| Spur | 313 | 3 | 2 | 1 | 0 | 6 | 301 |
| Copper | 316 | 0 | 0 | 0 | 0 | 0 | 316 |
| Pin-hole | 325 | 0 | 0 | 0 | 0 | 5 | 320 |
| **ALL** | **2095** | **56** | **91** | **3** | **1** | **102** | **1842** |

## 3. Open / Short deep dive (IoU 0.30)

### Open

- GT defects: **447**
- With any overlap (IoU>=0.10): **414** (92.6%)
- Matched at IoU>=0.30 / >=0.50: **413** / **366**
- Median best IoU: **0.650** (p25 0.535, p75 0.761)
- Median GT / morphology box area ratio: **1.418** (linear scale ~1.19)
- Morphology box fully inside GT: **76.8%**
- Best-candidate status among IoU>=0.30 matches: `{'accepted': 411, 'low_confidence': 1, 'rejected': 1}`
- Best-candidate CNN class among IoU>=0.30 matches: `{'open': 329, 'mousebite': 67, 'spur': 10, 'copper': 5, 'no_defect': 1, 'short': 1}`
- Best-candidate fused/final class among IoU>=0.30 matches: `{'open': 352, 'mousebite': 57, 'spur': 2, 'no_defect': 1, 'short': 1}`
- Best-candidate morphology class among IoU>=0.30 matches: `{'Open': 396, 'Short': 6, 'Mousebite': 5, 'Spur': 4, 'Copper': 1, 'Pin-hole': 1}`
- Candidates whose crop covers <=95% of the GT: **398**

### Short

- GT defects: **318**
- With any overlap (IoU>=0.10): **298** (93.7%)
- Matched at IoU>=0.30 / >=0.50: **292** / **265**
- Median best IoU: **0.662** (p25 0.547, p75 0.774)
- Median GT / morphology box area ratio: **1.2993** (linear scale ~1.14)
- Morphology box fully inside GT: **68.5%**
- Best-candidate status among IoU>=0.30 matches: `{'accepted': 292}`
- Best-candidate CNN class among IoU>=0.30 matches: `{'short': 187, 'pin-hole': 69, 'spur': 35, 'copper': 1}`
- Best-candidate fused/final class among IoU>=0.30 matches: `{'short': 285, 'pin-hole': 6, 'copper': 1}`
- Best-candidate morphology class among IoU>=0.30 matches: `{'Short': 283, 'Spur': 6, 'Pin-hole': 2, 'Copper': 1}`
- Candidates whose crop covers <=95% of the GT: **278**

## 4. Candidate-level rejection analysis

- Total candidates: **2861**
- Status counts: `{'accepted': 2271, 'rejected': 566, 'low_confidence': 24}`
- Candidates with width or height < 15 px: **26** (tiny boxes are the remaining crop-quality risk; the fixed pipeline applies a minimum 3 px pad and a 1.6x centre-preserving expansion)

Key point: in the baseline, recall loss was dominated by box geometry, not by the reject filter. Compare the `Fix status` section and category counts here against the baseline report to quantify the change.

## 5. Evidence files

- Per-GT outcomes: `outputs\experiments\hybrid_fix\test\error_analysis\per_gt_outcomes.csv`
- Category summary: `outputs\experiments\hybrid_fix\test\error_analysis\category_summary.csv`
- Root-cause summary: `outputs\experiments\hybrid_fix\test\error_analysis\root_cause_summary.json`
- Open/Short detail: `outputs\experiments\hybrid_fix\test\error_analysis\open_short_detail.csv`
- Failure visualisations: `outputs\experiments\hybrid_fix\test\error_analysis\visualizations` (16 images)

## 6. Diagnosis

1. **Bounding-box convention mismatch (dominant in baseline).** The morphology detector returns tight component boxes while PCBData GT boxes are annotated with generous context. Expanding boxes by 1.6 (centre-preserving) was selected on validation and applied here; the `Best-scale median` column shows whether boxes still need expansion.
2. **CNN input distribution shift.** Baseline candidate crops came from tight boxes, so the defect occupied a larger fraction of the 128x128 input than in GT-derived training crops, driving Open->Mousebite and Short->Pin-hole/Spur confusion. The fix now expands boxes and uses training-consistent padding (min 3 px, inclusive end).
3. **Candidate crop padding implementation drift.** Training crops use `pad=max(3,int(0.20*w))` and `x2+1`; the baseline candidate generator used `int(0.20*w)` with no minimum and no +1. Fixed optionally via `--min-pad 3 --inclusive-end`.
4. **Confidence filtering / classification fusion.** Lowering the threshold alone does not address box geometry; on validation a modest threshold reduction plus conservative morphology-specialist overrides for Short/Open improved Open/Short recall. Both were selected on validation only.
5. **SURF registration is not the cause.** All group-test images registered; best-candidate centres align with GT centres.

## 7. Applied fix (selected on validation)

- Centre-preserving box expansion factor **1.6** and training-consistent crop padding (`min_pad=3`, `inclusive_end=True`), chosen on validation; group-test boxes need a larger optimal scale on average, so 1.6 is conservative for group-test.
- Confidence threshold **0.35** with conservative morphology specialist fusion for Short and Open (`configs/hybrid_fusion_val.json`), also selected on validation.
- This report reflects the artifacts in `--hybrid-dir`; compare its category counts with the baseline report for the before/after evidence.
