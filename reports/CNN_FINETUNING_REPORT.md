# CNN Fine-Tuning Validation Report

## Decision

**Reject fine-tuning as the default deployed CNN for now.**  The fine-tuned
checkpoint improves candidate classification, matched-box classification, and
mAP, but it lowers end-to-end hybrid detection F1 at both required operating
points because recall falls materially.  In particular, at IoU 0.30 it changes
from 0.9608 to 0.9514 F1 and adds 34 false negatives (44 to 78); at IoU 0.50 it
changes from 0.9423 to 0.9343 F1 and adds 32 false negatives (66 to 98).

This is a fixed-artifact comparison.  No model was trained, no threshold or
fusion rule was changed, and no Group-Test or full pipeline was run while
preparing this report.  Both checkpoints are retained.

## Evidence inspected

- `outputs/experiments/cnn_finetune/comparison.json`
- `outputs/experiments/cnn_finetune/finetune_summary.json`
- Baseline candidate output:
  `outputs/experiments/hybrid_fix/val/hybrid_thr40_tta/candidate_predictions.csv`
- Fine-tuned candidate output:
  `outputs/experiments/cnn_finetune/hybrid_val/candidate_predictions.csv`
- Both `evaluation/metrics_hybrid.json`, `ap_metrics.json`,
  `per_class_detection_metrics.csv`, hybrid-final classification reports, and
  hybrid-final confusion matrices at IoU 0.30 and 0.50.

## Dataset preparation and split integrity

Fine-tuning used `finetune_manifest.csv` with 6,047 candidate crops: 4,979
training crops from 798 image groups and 1,068 Validation crops from 200 image
groups.  The train/Validation group intersection is **zero**.

Validation class counts were Copper 168, Mousebite 183, No Defect 120, Open
165, Pin-hole 213, Short 92, and Spur 127.  Thus the candidate classifier
comparison in `comparison.json` uses exactly 1,068 labeled Validation crops
for both checkpoints.

The two `candidate_predictions.csv` artifacts each contain 1,296 morphology
candidates from the same 200 Validation images.  Exact `(image_id,
defect_idx)` key-set comparison found the complete 1,296-candidate sets
identical.  Joining those keys to the fine-tuning manifest identifies the same
1,068 labeled Validation candidates in each output (1,068 matched; zero
missing).  The CSVs do not themselves carry a ground-truth label column; the
labeled subset is supplied by the manifest.

## Configuration parity

Both integrations use the same candidate source
`outputs/experiments/hybrid_fix/val/cand_thr40_200/candidates.csv`, 200
Validation images, and 1,296 candidates.  They use **D8** probability
averaging, confidence threshold **0.35**, `no_defect` rejection, and the same
enabled fusion configuration
`configs/hybrid_fusion_val.json`:

- `short_override_from = [pin-hole, spur]`
- `open_override_from = [spur, copper]`
- `open_margin = 0.6`

Only the CNN checkpoint differs.  Fusion override counts differ because model
predictions differ; the rules and configuration are identical.

## Fine-tuning history and early stopping

The run was configured for at most five epochs with patience two, batch size
32, learning rate 0.0002, weight decay 0.0001, input size 128, and seed 42.
It ran three epochs (324.7 seconds) and retained epoch 1, the best Validation
Macro-F1 epoch.  The two later epochs did not surpass its Macro-F1, satisfying
the configured early-stopping patience.

| Epoch | Train loss | Train Macro-F1 | Validation loss | Validation Accuracy | Validation Macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 1 (selected) | 0.3126 | 0.9131 | 0.7655 | 0.8717 | 0.8592 |
| 2 | 0.2692 | 0.9220 | 0.7395 | 0.8661 | 0.8531 |
| 3 | 0.2650 | 0.9206 | 0.7322 | 0.8680 | 0.8544 |

## Candidate-classification comparison

These figures are the fixed 1,068-label candidate classification comparison
from `comparison.json`, before end-to-end detection accounting.

| Metric | Baseline | Fine-tuned | Change (pp) |
|---|---:|---:|---:|
| Accuracy | 85.67% | 87.08% | +1.40 |
| Macro-F1 | 84.37% | 85.68% | +1.31 |
| Weighted-F1 | 85.58% | 87.04% | +1.46 |

| True class: F1 | Baseline | Fine-tuned | Change (pp) |
|---|---:|---:|---:|
| Copper | 92.64% | 95.88% | +3.24 |
| Mousebite | 84.21% | 86.78% | +2.57 |
| No Defect | 73.97% | 74.71% | +0.74 |
| Open | 86.14% | 85.31% | -0.82 |
| Pin-hole | 92.94% | 96.00% | +3.06 |
| Short | 81.72% | 84.95% | +3.23 |
| Spur | 78.95% | 76.11% | -2.84 |

The Open/Mousebite error direction changes rather than uniformly improving:

| Candidate confusion | Baseline | Fine-tuned | Change |
|---|---:|---:|---:|
| Open -> Mousebite | 12 | 21 | +9 |
| Mousebite -> Open | 12 | 5 | -7 |

Fine-tuning improves Short candidate F1 by 3.23 pp and Mousebite by 2.57 pp,
while Spur is the principal regression (−2.84 pp).  Open F1 falls slightly,
despite fewer Mousebite-to-Open errors, because Open-to-Mousebite errors rise.

## End-to-end hybrid detection comparison

All values below are for `hybrid_final` on the same Validation images, with
the unchanged 0.35/D8/fusion operating point.  Precision and recall use
greedy one-to-one matching.

| IoU | Metric | Baseline | Fine-tuned | Change (pp) |
|---:|---|---:|---:|---:|
| 0.30 | Precision | 95.88% | 96.94% | +1.05 |
| 0.30 | Recall | 96.29% | 93.42% | -2.87 |
| 0.30 | Detection F1 | 96.08% | 95.14% | -0.94 |
| 0.50 | Precision | 94.03% | 95.18% | +1.15 |
| 0.50 | Recall | 94.43% | 91.73% | -2.70 |
| 0.50 | Detection F1 | 94.23% | 93.43% | -0.81 |

| End-to-end ranking / matched-box metric | Baseline | Fine-tuned | Change (pp) |
|---|---:|---:|---:|
| mAP @ IoU 0.30 | 82.25% | 83.75% | +1.50 |
| mAP @ IoU 0.50 | 79.51% | 81.24% | +1.73 |
| mAP @ IoU 0.50:0.95 | 37.30% | 38.19% | +0.89 |
| Matched-box classification accuracy @ IoU 0.30 | 90.18% | 92.68% | +2.50 |
| Matched-box classification Macro-F1 @ IoU 0.30 | 90.24% | 92.63% | +2.38 |
| Matched-box classification accuracy @ IoU 0.50 | 90.26% | 92.64% | +2.38 |
| Matched-box classification Macro-F1 @ IoU 0.50 | 90.29% | 92.55% | +2.26 |

The fine-tuned operating point accepts 1,142 candidates versus 1,190 for the
baseline and rejects 148 as `no_defect` versus 102.  This higher precision and
mAP is accompanied by lower recall, which is why the operating-point F1
regresses despite the classification gains.

### End-to-end class analysis

Per-class *detection* F1 (therefore including localization, acceptance, and
class assignment) is as follows.

| Class | F1 @0.30 baseline | Fine-tuned | Change (pp) | F1 @0.50 baseline | Fine-tuned | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Open | 84.91% | 86.01% | +1.09 | 83.19% | 84.36% | +1.17 |
| Short | 86.17% | 86.91% | +0.74 | 80.32% | 80.78% | +0.46 |
| Mousebite | 81.41% | 83.90% | +2.49 | 81.41% | 83.90% | +2.49 |
| Spur | 80.00% | 78.34% | -1.66 | 77.75% | 75.80% | -1.95 |
| Copper | 92.64% | 96.14% | +3.50 | 92.64% | 96.14% | +3.50 |
| Pin-hole | 95.10% | 96.91% | +1.81 | 95.10% | 96.91% | +1.81 |

For matched hybrid-final boxes at IoU 0.30, the confusion matrices show Open
-> Mousebite improving from **16 to 4**, but Mousebite -> Open worsening from
**23 to 32**.  The same counts appear at IoU 0.50.  Fine-tuning improves most
per-class end-to-end F1s, including Short and Mousebite, but reduces Spur F1
and, more importantly, reduces total recovered defects.

## Checkpoints and integrity

| Checkpoint | Path | SHA256 |
|---|---|---|
| Original baseline (preserved) | `outputs/cnn/best_model.pth` | `cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864` |
| Fine-tuned (preserved) | `outputs/experiments/cnn_finetune/best_model.pth` | `f04412f7fcac58e1a343e10d4d59f7383e777eb6fe4c53395257b6e3a5f5f132` |

The freshly computed SHA256 of the original checkpoint is
`cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864`, exactly
matching the pre-fine-tuning hash recorded in `finetune_summary.json` and the
baseline integration summary.  The original checkpoint was not overwritten.

## Known limitations

- This is a Validation-only decision.  The fusion configuration itself was
  selected on Validation, so these figures are not an unbiased final-test
  estimate.  No Group-Test was used.
- Candidate classification and matched-box classification isolate different
  subsets from the final operating point; the latter's matched count changes
  when candidate acceptance changes.  Detection F1 is therefore the primary
  deployment criterion here.
- mAP increases while fixed-threshold F1 falls.  mAP summarizes
  confidence-ranked behavior; it does not negate the observed recall loss at
  the locked 0.35 operating point.
- The full candidate output contains 1,296 morphology candidates, of which
  1,068 are labeled fine-tuning Validation candidates.  The latter labels are
  provided by the manifest rather than a field in `candidate_predictions.csv`.
- No alternative threshold, fusion configuration, or post-processing was
  explored, by design.

## Lightweight final checks

Artifact presence, manifest split counts, candidate-key equality, checkpoint
hashes, and the JSON/CSV inputs listed above were verified.  A Python syntax
check was attempted only as a lightweight check; the repository has no
`scripts/*.py` expansion in this shell, so that invocation did not compile any
source files.  No pipeline stage was run as a substitute.
