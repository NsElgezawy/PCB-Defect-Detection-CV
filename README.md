# PCB Defect Detection CV

An end-to-end computer-vision pipeline for PCB defect detection and classification. It aligns a template/test pair with SURF features, detects candidate defects with morphology, classifies candidate crops with a CNN, and combines the two with a fixed validation-selected fusion policy.

The adopted configuration is the original CNN checkpoint plus the fixed hybrid settings documented below. A later fine-tuned checkpoint is retained locally only as a rejected experiment and is intentionally excluded from Git. See [the fine-tuning decision report](reports/CNN_FINETUNING_REPORT.md).

## Pipeline

```text
template + test PCB images
          |
          v
SURF registration -> registered image / validity mask
          |
          v
morphological detector -> defect boxes
          |
          v
candidate crop generation -> CNN candidate classifier
          |
          v
confidence gating + morphology specialist fusion -> final detections
          |
          v
hybrid evaluation
```

### Defect classes

The CNN label order is stored in `class_mapping.json`:

- Copper
- Mousebite
- No Defect (candidate rejection class)
- Open
- Pin-hole
- Short
- Spur

## Repository layout

```text
configs/                         Validation-selected hybrid fusion policy
src/                             Registration, morphology, CNN, and evaluation code
tests/                           Lightweight regression tests
reports/                         Versioned experiment and decision reports
docs/                            Local project-structure documentation
cnn_crops/*.csv                  CNN crop manifests (crops are generated and ignored)
test_manifest.csv                Image/annotation paths for test-style samples
trainval_manifest.csv            Image/annotation paths for train/validation-style samples
class_mapping.json               CNN class-index mapping
normalization.json               Frozen CNN preprocessing statistics
outputs/cnn/best_model.pth       Adopted original CNN checkpoint
notebooks/SURF_Registration.ipynb          Registration exploration notebook
notebooks/preparation_of_data.ipynb        Dataset-preparation notebook
```

Generated data is deliberately not versioned: `PCBData/`, crop images, registration artifacts, logs, evaluation outputs, and experimental outputs are all excluded by `.gitignore`.

## Requirements

Use Python 3.11 (the completed artifacts were produced with Python 3.11.9). The runtime dependencies are listed in `requirements.txt`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`mahotas` supplies the SURF implementation. PyTorch installation can be platform-specific; if the generic `pip` installation is unsuitable for your CPU/CUDA environment, install the matching `torch` and `torchvision` wheels first, then install the remaining packages from `requirements.txt`.

## Dataset and manifests

This repository does not redistribute the PCB dataset. The checked-in manifests reference the original local relative layout, so place the downloaded dataset at the repository root exactly as follows:

```text
PCB-Defect-Detection-CV/
  PCBData/
    group20085/
      20085/
        20085291_temp.jpg
        20085291_test.jpg
      20085_not/
        20085291.txt
    ...
```

The source dataset location is not embedded in the project artifacts, so this README intentionally does not invent an external download URL. Obtain the same PCB dataset used to create `test_manifest.csv` and `trainval_manifest.csv`, then preserve the paths recorded in those manifests: `PCBData\group<group>\<group>\<sample>_temp.jpg`, `PCBData\group<group>\<group>\<sample>_test.jpg`, and `PCBData\group<group>\<group>_not\<sample>.txt`.

Required manifests:

- `test_manifest.csv`: template/test/annotation paths for test-style samples.
- `trainval_manifest.csv`: template/test/annotation paths used by morphology training/calibration paths.
- `cnn_crops/cnn_manifest_clean.csv`: CNN split and crop manifest. Its crop files are generated under `cnn_crops/<split>/<class>/` by the data-prep workflow; they are not committed.
- `cnn_crops/cnn_manifest.csv` and `cnn_crops/crops_manifest.csv`: source crop manifests retained for traceability.

## Adopted model and configuration

The adopted CNN checkpoint is tracked because it is small enough to distribute:

```text
outputs/cnn/best_model.pth
SHA256: cb13633e863fbb2c62db632966d5e811184fb92b535630c7e3b7599cff07c864
```

Use the fixed adopted pipeline configuration:

| Component | Adopted value |
|---|---|
| Candidate box expansion | `1.6` |
| Minimum crop padding | `3` px |
| Morphology threshold | `binary`, threshold `40` |
| CNN confidence threshold | `0.35` |
| Test-time augmentation | `d8` |
| Fusion policy | `configs/hybrid_fusion_val.json` |

The fusion configuration was selected on Validation and is not a substitute for an independent final-test selection procedure. The fine-tuned checkpoint at `outputs/experiments/cnn_finetune/best_model.pth` is rejected and ignored.

## Run the adopted pipeline

Run these commands from the repository root after the dataset, generated CNN crops, manifests, dependencies, and adopted checkpoint are in place. The arguments below match the current script interfaces and preserve the adopted values. They produce a group-disjoint run; use a distinct output directory for any new run to avoid overwriting existing artifacts.

### 1. SURF registration

```powershell
python src/surf_registration.py `
  --cnn-manifest cnn_crops/cnn_manifest_clean.csv `
  --test-manifest test_manifest.csv `
  --split group_test `
  --output-dir outputs/surf_group_test
```

### 2. Morphological detection

```powershell
python src/evaluate_morph.py `
  --surf-dir outputs/surf_group_test `
  --manifest test_manifest.csv `
  --output outputs/morph_group_test `
  --threshold binary `
  --diff-threshold 40 `
  --min-area 40 `
  --max-area 8000 `
  --min-aspect 0.15 `
  --max-aspect 6.0 `
  --open-k 3 --close-k 5 --dilate-k 3 `
  --kernel-shape ellipse `
  --morph-method default `
  --valid-erode 3 --diff-tolerance 2 `
  --min-score 0.25 --min-thickness 1.5 `
  --classifier topo `
  --iou 0.3 `
  --save-maps 0 --save-vis 0
```

### 3. Candidate generation

```powershell
python src/generate_morph_candidates.py `
  --detections outputs/morph_group_test/detections.json `
  --test-manifest test_manifest.csv `
  --output-dir outputs/morph_group_test `
  --pad-fraction 0.20 `
  --expand-factor 1.6 `
  --min-pad 3 `
  --inclusive-end
```

### 4. CNN integration

```powershell
python src/integrate_cnn.py `
  --candidates outputs/morph_group_test/candidates.csv `
  --checkpoint outputs/cnn/best_model.pth `
  --output-dir outputs/hybrid_group_test `
  --normalization normalization.json `
  --class-mapping class_mapping.json `
  --confidence-threshold 0.35 `
  --tta d8 `
  --fusion-config configs/hybrid_fusion_val.json `
  --no-visualizations
```

### 5. Hybrid evaluation

```powershell
python -m src.evaluate_hybrid `
  --cnn-manifest cnn_crops/cnn_manifest_clean.csv `
  --manifest test_manifest.csv `
  --split group_test `
  --surf-dir outputs/surf_group_test `
  --morph-dir outputs/morph_group_test `
  --hybrid-dir outputs/hybrid_group_test `
  --cnn-eval-metrics outputs/cnn/test_metrics.json `
  --report reports/HYBRID_PIPELINE_EVALUATION_REPORT.md
```

`src/run_morph_group_test.py` is a convenience wrapper for steps 2 and 3. It uses the same morphology and crop settings shown above, but the individual commands are listed to make the pipeline boundary explicit.

## Training the original CNN from scratch

Training is optional and is not required to run the adopted checkpoint. First run the data-preparation workflow so that all crop files referenced by `cnn_crops/cnn_manifest_clean.csv` exist. Then run:

```powershell
python src/train_cnn.py `
  --manifest cnn_crops/cnn_manifest_clean.csv `
  --output-dir outputs/cnn `
  --normalization normalization.json `
  --class-mapping class_mapping.json `
  --epochs 20 `
  --batch-size 32 `
  --lr 0.002 `
  --weight-decay 0.0001 `
  --seed 42 `
  --input-size 128 `
  --patience 6
```

This command writes a new checkpoint under `outputs/cnn/`. Do not overwrite the tracked adopted checkpoint when reproducing experiments; use a separate output directory if preservation is required.

## Outputs and metrics

Typical run outputs are intentionally ignored by Git:

```text
outputs/surf_group_test/                 Registered images and registration summary
outputs/morph_group_test/                Detections, candidate CSV, and generated crops
outputs/hybrid_group_test/               Candidate predictions and final detections
outputs/hybrid_group_test/evaluation/    Metrics, per-class reports, confusion matrices, AP
reports/                                 Human-readable evaluation and decision reports
```

The adopted Validation result from the completed fixed-artifact comparison is:

| Metric | Baseline original CNN |
|---|---:|
| Detection precision @ IoU 0.30 | 95.88% |
| Detection recall @ IoU 0.30 | 96.29% |
| **Class-agnostic Detection F1 @ IoU 0.30** | **96.08%** |
| Detection precision @ IoU 0.50 | 94.03% |
| Detection recall @ IoU 0.50 | 94.43% |
| **Class-agnostic Detection F1 @ IoU 0.50** | **94.23%** |
| mAP @ IoU 0.30 / 0.50 | 82.25% / 79.51% |
| Matched-box classification accuracy @ IoU 0.30 | 90.18% |
| Matched-box classification Macro-F1 @ IoU 0.30 | 90.24% |

Detection F1 measures whether a predicted box matches any ground-truth defect at the specified IoU. It is class-agnostic. Matched-box classification accuracy and Macro-F1 are class-aware: they measure the correctness of labels only after boxes have been matched. They should not be compared as if they were the same metric.

Full class-level trade-offs, confusion matrices, threshold parity, and the fine-tuning reject decision are in [reports/CNN_FINETUNING_REPORT.md](reports/CNN_FINETUNING_REPORT.md).

## Reproduction notes and limitations

- The original model is the adopted checkpoint. The fine-tuned CNN improved candidate classification but reduced fixed-threshold end-to-end Detection F1; it is not published as a deployable model.
- The fusion policy was selected on Validation, so Validation performance is not an independent final-test estimate.
- SURF registration quality and morphology thresholds strongly affect recall. Re-run calibration only on an appropriate validation partition.
- Crop images, generated candidate outputs, dataset images, and experiment logs are intentionally excluded from version control. A fresh reproduction requires regenerating them from the dataset and checked-in manifests.
- Do not commit datasets, local secrets, virtual environments, or rejected experimental checkpoints.

## Tests

Run lightweight regression tests without training or running the full pipeline:

```powershell
python -m pytest tests -q
python -m py_compile src/*.py tests/*.py
```
