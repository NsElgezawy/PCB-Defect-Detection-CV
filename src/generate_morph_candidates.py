"""Generate CNN-ready candidate crops from morphology detections.

Reads ``<morph_dir>/detections.json`` (boxes already mapped back to original
test-image coordinates) and writes ``<morph_dir>/candidates.csv`` plus
``candidate_crops/<sample_id>/`` exactly as expected by ``src/integrate_cnn.py``.

Two calibrations are supported and both default to the legacy behaviour:

* ``--expand-factor`` scales every detection box about its centre before the
  crop is taken. Morphology returns tight component boxes while PCBData GT
  boxes are annotated with context; expanding boxes (and crops) removes this
  representation mismatch and makes the CNN input match its GT-derived
  training crops.
* ``--min-pad 3 --inclusive-end`` reproduces the training crop recipe
  (``pad=max(3, int(0.20*w))``, ``x2+1``). Without them the legacy candidate
  padding ``int(0.20*w)`` (no minimum, exclusive end) is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from morphological_detector import CLASS_NAMES

DEFAULT_PAD_FRACTION = 0.20
DEFAULT_EXPAND_FACTOR = 1.0
DEFAULT_MIN_PAD = 0
DEFAULT_INCLUSIVE_END = False


def norm_id(value) -> str:
    text = str(value).strip()
    return text.zfill(8) if text.isdigit() else text


def resolve(path_str: str) -> Path:
    path = Path(str(path_str).replace("\\", "/"))
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_test_paths(path: Path) -> Dict[str, str]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {norm_id(r["sample_id"]): str(r["test_path"]).replace("\\", "/") for _, r in df.iterrows()}


def _slug(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def generate_candidates(
    detections_path: Path,
    test_manifest: Path,
    output_dir: Path,
    pad_fraction: float = DEFAULT_PAD_FRACTION,
    expand_factor: float = DEFAULT_EXPAND_FACTOR,
    min_pad: int = DEFAULT_MIN_PAD,
    inclusive_end: bool = DEFAULT_INCLUSIVE_END,
) -> Dict:
    with open(detections_path, "r", encoding="utf-8") as fh:
        detections = json.load(fh)
    test_paths = load_test_paths(test_manifest)

    crops_root = output_dir / "candidate_crops"
    crops_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    images_with_candidates = 0
    images_missing_source = 0
    skipped_detections = 0

    for sid in sorted(detections):
        dets = detections[sid] or []
        test_rel = test_paths.get(sid)
        if test_rel is None:
            images_missing_source += 1
            continue
        source = resolve(test_rel)
        if not source.is_file():
            images_missing_source += 1
            continue

        image = cv2.imread(str(source))
        if image is None:
            images_missing_source += 1
            continue
        height, width = image.shape[:2]

        if dets:
            images_with_candidates += 1
            sample_crop_dir = crops_root / sid
            sample_crop_dir.mkdir(parents=True, exist_ok=True)

        for idx, det in enumerate(dets, start=1):
            box = det.get("box") or []
            if len(box) != 4:
                skipped_detections += 1
                continue
            x1, y1, x2, y2 = (int(round(float(v))) for v in box)
            orig_box = (x1, y1, x2, y2)
            if expand_factor != 1.0:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                hw = (x2 - x1) * expand_factor / 2.0
                hh = (y2 - y1) * expand_factor / 2.0
                x1, y1 = int(round(cx - hw)), int(round(cy - hh))
                x2, y2 = int(round(cx + hw)), int(round(cy + hh))
            x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width))
            y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                skipped_detections += 1
                continue

            pad_x = int((x2 - x1) * pad_fraction)
            pad_y = int((y2 - y1) * pad_fraction)
            if min_pad > 0:
                pad_x = max(min_pad, pad_x)
                pad_y = max(min_pad, pad_y)
            end_bump = 1 if inclusive_end else 0
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(width, x2 + pad_x + end_bump)
            cy2 = min(height, y2 + pad_y + end_bump)

            class_id = det.get("class_id")
            if class_id in CLASS_NAMES:
                class_name = CLASS_NAMES[class_id]
            else:
                class_name = str(det.get("class") or "unknown")
            slug = _slug(class_name)

            crop_name = f"{sid}_defect{idx:03d}_{slug}.jpg"
            crop_abs = sample_crop_dir / crop_name
            crop = image[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                skipped_detections += 1
                continue
            cv2.imwrite(str(crop_abs), crop)

            crop_rel = crop_abs.relative_to(PROJECT_ROOT).as_posix()
            rows.append(
                {
                    "image_id": sid,
                    "defect_idx": idx,
                    "class_id": int(class_id) if class_id is not None else "",
                    "class_name": class_name,
                    "score": float(det.get("score", 0.0)),
                    "bbox_x1": x1,
                    "bbox_y1": y1,
                    "bbox_x2": x2,
                    "bbox_y2": y2,
                    "orig_bbox_x1": orig_box[0],
                    "orig_bbox_y1": orig_box[1],
                    "orig_bbox_x2": orig_box[2],
                    "orig_bbox_y2": orig_box[3],
                    "expand_factor": float(expand_factor),
                    "crop_x1": cx1,
                    "crop_y1": cy1,
                    "crop_x2": cx2,
                    "crop_y2": cy2,
                    "crop_width": cx2 - cx1,
                    "crop_height": cy2 - cy1,
                    "crop_path": crop_rel,
                    "source_test_path": test_rel,
                }
            )

    columns = [
        "image_id", "defect_idx", "class_id", "class_name", "score",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "orig_bbox_x1", "orig_bbox_y1", "orig_bbox_x2", "orig_bbox_y2",
        "expand_factor",
        "crop_x1", "crop_y1", "crop_x2", "crop_y2",
        "crop_width", "crop_height", "crop_path", "source_test_path",
    ]
    candidates_path = output_dir / "candidates.csv"
    pd.DataFrame(rows, columns=columns).to_csv(candidates_path, index=False)

    summary = {
        "stage": "morph_candidate_generation",
        "detections_json": str(detections_path),
        "images_in_detections": len(detections),
        "images_with_candidates": images_with_candidates,
        "images_missing_source": images_missing_source,
        "candidates": len(rows),
        "skipped_detections": skipped_detections,
        "pad_fraction": pad_fraction,
        "expand_factor": expand_factor,
        "min_pad": min_pad,
        "inclusive_end": inclusive_end,
        "candidates_csv": str(candidates_path),
        "candidate_crops_dir": str(crops_root),
    }
    with open(output_dir / "candidate_generation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate candidate crops from morphology detections.")
    p.add_argument("--detections", type=Path, default=PROJECT_ROOT / "outputs" / "morph_group_test" / "detections.json")
    p.add_argument("--test-manifest", type=Path, default=PROJECT_ROOT / "test_manifest.csv")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "morph_group_test")
    p.add_argument("--pad-fraction", type=float, default=DEFAULT_PAD_FRACTION)
    p.add_argument("--expand-factor", type=float, default=DEFAULT_EXPAND_FACTOR,
                   help="Centre-preserving box scale applied before cropping (1.0 = legacy).")
    p.add_argument("--min-pad", type=int, default=DEFAULT_MIN_PAD,
                   help="Minimum crop padding in px (3 = training recipe).")
    p.add_argument("--inclusive-end", action="store_true", default=DEFAULT_INCLUSIVE_END,
                   help="Add +1 to the crop right/bottom (training recipe uses +=1).")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = generate_candidates(
        args.detections, args.test_manifest, args.output_dir.resolve(),
        args.pad_fraction, args.expand_factor, args.min_pad, args.inclusive_end,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
