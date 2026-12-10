"""Run morphology detection over the group-test SURF outputs and build candidates.

Wraps the existing ``src.evaluate_morph.py`` CLI (so morphology-only metrics are
produced by the original implementation), times it, then generates CNN-ready
candidate crops via ``src.generate_morph_candidates``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.evaluate_morph as em  # noqa: E402
from src.generate_morph_candidates import generate_candidates  # noqa: E402


def main() -> int:
    surf_dir = PROJECT_ROOT / "outputs" / "surf_group_test"
    morph_dir = PROJECT_ROOT / "outputs" / "morph_group_test"
    test_manifest = PROJECT_ROOT / "test_manifest.csv"

    argv = [
        "evaluate_morph",
        "--surf-dir", str(surf_dir),
        "--manifest", str(test_manifest),
        "--output", str(morph_dir),
        "--threshold", "binary",
        "--diff-threshold", "40",
        "--min-area", "40",
        "--max-area", "8000",
        "--min-aspect", "0.15",
        "--max-aspect", "6.0",
        "--open-k", "3",
        "--close-k", "5",
        "--dilate-k", "3",
        "--kernel-shape", "ellipse",
        "--morph-method", "default",
        "--hat-kernel", "15",
        "--hitmiss-inner", "3",
        "--hitmiss-outer", "9",
        "--method-dilate", "5",
        "--valid-erode", "3",
        "--diff-tolerance", "2",
        "--min-score", "0.25",
        "--min-thickness", "1.5",
        "--classifier", "topo",
        "--iou", "0.3",
        "--save-maps", "0",
        "--save-vis", "0",
    ]

    old_argv = sys.argv
    sys.argv = argv
    morph_start = time.time()
    try:
        em.main()
    finally:
        sys.argv = old_argv
    morph_duration = time.time() - morph_start

    cand_start = time.time()
    cand_summary = generate_candidates(
        detections_path=morph_dir / "detections.json",
        test_manifest=test_manifest,
        output_dir=morph_dir,
        pad_fraction=0.20,
        expand_factor=1.6,
        min_pad=3,
        inclusive_end=True,
    )
    cand_duration = time.time() - cand_start

    timing = {
        "stage": "morphology_group_test",
        "morphology_duration_sec": round(morph_duration, 3),
        "candidate_generation_duration_sec": round(cand_duration, 3),
        "total_duration_sec": round(morph_duration + cand_duration, 3),
        "candidates": cand_summary["candidates"],
        "images_with_candidates": cand_summary["images_with_candidates"],
        "images_in_detections": cand_summary["images_in_detections"],
        "outputs": {
            "detections": str(morph_dir / "detections.json"),
            "metrics": str(morph_dir / "metrics.json"),
            "candidates": str(morph_dir / "candidates.csv"),
            "candidate_crops": str(morph_dir / "candidate_crops"),
        },
    }
    with open(morph_dir / "timing.json", "w", encoding="utf-8") as fh:
        json.dump(timing, fh, indent=2)
    print(json.dumps(timing, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
