"""Regression tests for the hybrid Open/Short fix.

Run with: python -m pytest tests/test_hybrid_fix.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from integrate_cnn import decide, dihedral_image, fuse_prediction  # noqa: E402
from surf_registration import (  # noqa: E402
    _identity_fallback,
    near_identical_mad,
)

FUSION = {
    "short_override_from": ["pin-hole", "spur"],
    "open_override_from": ["spur", "copper"],
    "open_margin": 0.6,
}


def test_decide_no_defect_is_always_rejected() -> None:
    assert decide("no_defect", 0.99, 0.35) == ("rejected", False, "no_defect")


def test_decide_confidence_threshold() -> None:
    assert decide("open", 0.34, 0.35) == ("low_confidence", False, "")
    assert decide("open", 0.35, 0.35) == ("accepted", True, "open")


def test_fusion_disabled_by_default() -> None:
    probs = {"open": 0.1, "mousebite": 0.7}
    assert fuse_prediction("mousebite", probs, "open", None) == ("mousebite", False, "")


def test_short_specialist_overrides_pin_hole_and_spur() -> None:
    probs = {"pin-hole": 0.8, "short": 0.1}
    assert fuse_prediction("pin-hole", probs, "short", FUSION) == (
        "short", True, "morph_short_specialist")
    assert fuse_prediction("spur", probs, "short", FUSION) == (
        "short", True, "morph_short_specialist")


def test_short_specialist_does_not_override_confident_other_classes() -> None:
    probs = {"open": 0.8}
    assert fuse_prediction("open", probs, "short", FUSION) == ("open", False, "")


def test_open_margin_rule() -> None:
    close = {"open": 0.50, "mousebite": 0.60}
    assert fuse_prediction("mousebite", close, "open", FUSION) == (
        "open", True, "morph_open_margin")
    far = {"open": 0.10, "mousebite": 0.80}
    assert fuse_prediction("mousebite", far, "open", FUSION) == ("mousebite", False, "")


def test_open_specialist_overrides_spur_copper() -> None:
    probs = {"spur": 0.6}
    assert fuse_prediction("spur", probs, "open", FUSION) == (
        "open", True, "morph_open_specialist")
    assert fuse_prediction("copper", probs, "open", FUSION) == (
        "open", True, "morph_open_specialist")


def test_dihedral_variants_preserve_size() -> None:
    image = Image.new("RGB", (128, 128), (10, 20, 30))
    for index in range(8):
        assert dihedral_image(image, index).size == image.size


def test_near_identical_mad_gate() -> None:
    ref = np.full((32, 32), 254, dtype=np.uint8)
    assert near_identical_mad(ref, ref) == 0.0
    shifted = ref.copy()
    shifted[4:8, 4:8] = 250
    assert near_identical_mad(ref, shifted) < 2.0
    different = np.where(ref > 0, 0, 255).astype(np.uint8)
    assert near_identical_mad(ref, different) > 2.0


def test_identity_fallback_recovers_low_texture_pair() -> None:
    ref_g = np.full((24, 24), 254, dtype=np.uint8)
    ref = np.repeat(ref_g[..., None], 3, axis=2)
    result = _identity_fallback(ref, ref, ref_g, ref_g, 0.0)
    assert result["metrics"]["Identity Fallback"] is True
    assert np.array_equal(result["homography"], np.eye(3))
    assert result["valid_mask"].all()


METRICS = (
    PROJECT_ROOT / "outputs" / "experiments" / "hybrid_fix" / "group_test_fix2"
    / "hybrid_tta_only" / "evaluation" / "metrics_hybrid.json"
)


@pytest.mark.skipif(not METRICS.is_file(), reason="final group-test artifacts not generated")
def test_final_group_test_metrics_do_not_regress() -> None:
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    det = data["detection_by_iou"]["hybrid_final"]
    assert det["0.30"]["f1"] >= 0.92
    assert det["0.50"]["f1"] >= 0.88
    assert data["map"]["hybrid_final"]["map_50"] >= 0.80
    per = {
        row["class_name"]: row
        for row in _per_class_rows(METRICS.parent / "per_class_detection_metrics.csv")
        if row["pipeline"] == "hybrid_final" and float(row["iou"]) == 0.3
    }
    assert per["Open"]["f1"] >= 0.82
    assert per["Short"]["f1"] >= 0.79


def _per_class_rows(path: Path):
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row = dict(row)
            for key in ("f1", "precision", "recall", "iou"):
                row[key] = float(row[key])
            yield row
