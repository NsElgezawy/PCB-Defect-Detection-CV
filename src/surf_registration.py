"""Batch SURF registration for the group-disjoint test set.

This module reuses the SURF registration implementation from
``notebooks/SURF_Registration.ipynb`` exactly (same constants and functions) but runs it
over every image in the group-disjoint test split, writing one output folder per
sample that ``src/evaluate_morph.py`` can consume.

Per-sample outputs (``<out_dir>/<sample_id>/``):
    registration_data.npz, aligned_test.png, aligned_test_gray.png,
    validity_mask.png, homography.npy, registration_metrics.json

Aggregate outputs (``<out_dir>/``):
    surf_summary.json, surf_metrics.csv, surf_failures.csv,
    surf_registration.log
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from skimage import color, feature, io, measure, transform
from skimage.metrics import structural_similarity as ssim
from mahotas.features import surf as mahotas_surf

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# SURF configuration (identical to notebooks/SURF_Registration.ipynb)
# ---------------------------------------------------------------------------
SURF_THRESHOLD = 0.1
MAX_POINTS = 1500
MATCH_RATIO = 0.8
TRANSFORM_KIND = "similarity"
RANSAC_RESIDUAL = 3.0
RANSAC_TRIALS = 5000
MIN_SAMPLES = {"similarity": 2, "affine": 3, "projective": 4}
TRANSFORMS = {
    "similarity": transform.SimilarityTransform,
    "affine": transform.AffineTransform,
    "projective": transform.ProjectiveTransform,
}

LOGGER = logging.getLogger("surf_registration")


# ---------------------------------------------------------------------------
# Registration functions (copied from notebooks/SURF_Registration.ipynb)
# ---------------------------------------------------------------------------
def to_gray_u8(image):
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[-1] == 4:
            image = image[..., :3]
        if image.shape[-1] == 1:
            image = image[..., 0]
        else:
            gray = color.rgb2gray(image)
            if gray.max() <= 1.0:
                gray = gray * 255
            return np.clip(gray, 0, 255).astype(np.uint8)
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            if image.max() <= 1.0:
                image = image * 255
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def load_image(path):
    image = io.imread(str(path))
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.ndim == 3:
        if image.shape[-1] == 4:
            image = image[..., :3]
        elif image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        else:
            image = image[..., :3]
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            if image.max() <= 1.0:
                image = image * 255
        image = np.clip(image, 0, 255).astype(np.uint8)
    gray = to_gray_u8(image)
    return image, gray


def detect_surf(gray, threshold=SURF_THRESHOLD, max_points=MAX_POINTS):
    if gray.ndim != 2:
        raise ValueError("SURF requires a grayscale image.")
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    points = mahotas_surf.surf(
        gray,
        nr_octaves=4,
        nr_scales=6,
        initial_step_size=1,
        threshold=threshold,
        max_points=max_points,
        descriptor_only=False,
    )
    if len(points) == 0:
        raise RuntimeError("SURF did not detect any keypoints.")
    if points.ndim != 2 or points.shape[1] < 70:
        raise RuntimeError(f"Unexpected SURF output shape: {points.shape}")
    xy = points[:, [1, 0]].astype(np.float32)
    descriptors = points[:, 6:].astype(np.float32)
    if len(xy) != len(descriptors):
        raise RuntimeError("Keypoint and descriptor mismatch.")
    if len(descriptors) == 0:
        raise RuntimeError("No descriptors were generated.")
    return xy, descriptors, points


def match(desc_mov, desc_ref, ratio=MATCH_RATIO):
    if len(desc_mov) == 0 or len(desc_ref) == 0:
        raise RuntimeError("Empty descriptor array.")
    if desc_mov.shape[1] != desc_ref.shape[1]:
        raise ValueError("Descriptor dimensions do not match.")
    matches = feature.match_descriptors(
        desc_mov,
        desc_ref,
        metric="euclidean",
        cross_check=True,
        max_ratio=ratio,
    )
    if len(matches) == 0:
        raise RuntimeError("No feature matches found.")
    return matches


def estimate(src, dst, kind=TRANSFORM_KIND, residual=RANSAC_RESIDUAL, trials=RANSAC_TRIALS):
    if kind not in TRANSFORMS:
        raise ValueError(f"Unknown transform type: {kind}")
    min_samples = MIN_SAMPLES[kind]
    if len(src) < min_samples + 1:
        raise RuntimeError("Not enough matches for RANSAC.")
    kwargs = {
        "min_samples": min_samples,
        "residual_threshold": residual,
        "max_trials": trials,
    }
    try:
        model, inliers = measure.ransac((src, dst), TRANSFORMS[kind], rng=0, **kwargs)
    except TypeError:
        model, inliers = measure.ransac(
            (src, dst), TRANSFORMS[kind], random_state=0, **kwargs
        )
    min_inliers = max(min_samples + 1, 4)
    if model is None or inliers is None or inliers.sum() < min_inliers:
        raise RuntimeError("RANSAC failed: Not enough valid inliers.")
    return model, inliers


def warp_to_ref(mov, model, out_shape):
    registered = transform.warp(
        mov, model.inverse, output_shape=out_shape, order=1,
        mode="constant", cval=0, preserve_range=True,
    )
    registered = np.clip(registered, 0, 255).astype(np.uint8)
    source_mask = np.ones(mov.shape[:2], dtype=np.uint8)
    valid = transform.warp(
        source_mask, model.inverse, output_shape=out_shape, order=0,
        mode="constant", cval=0, preserve_range=True,
    ) > 0.5
    return registered, valid


def ncc(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("NCC inputs must have the same shape.")
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12
    return float(np.sum(a * b) / denominator)


def evaluate(ref_g, mov_g_unregistered, reg_g, valid, model, src, dst, inliers):
    pred = model(src[inliers])
    rmse = float(
        np.sqrt(np.mean(np.sum((pred - dst[inliers]) ** 2, axis=1)))
    )
    mov_resized = transform.resize(
        mov_g_unregistered, ref_g.shape, preserve_range=True, anti_aliasing=True
    ).astype(np.uint8)
    ncc_before = ncc(ref_g, mov_resized)
    ncc_after = ncc(ref_g[valid], reg_g[valid])
    _, ssim_map = ssim(ref_g, reg_g, data_range=255, full=True)
    ssim_after = float(np.mean(ssim_map[valid]))
    return {
        "Inliers RMSE (px)": rmse,
        "SSIM After": ssim_after,
        "NCC After": ncc_after,
        "NCC Before": ncc_before,
        "Valid Pixel Ratio": float(valid.mean()),
    }


IDENTITY_FALLBACK_MAX_MAD = 2.0


def near_identical_mad(ref_gray, mov_gray) -> float:
    """Mean absolute gray-level difference after resizing to the reference."""
    resized = transform.resize(
        mov_gray, ref_gray.shape, preserve_range=True, anti_aliasing=True
    )
    return float(
        np.mean(np.abs(ref_gray.astype(np.float64) - resized.astype(np.float64)))
    )


def _identity_fallback(ref, mov, ref_g, mov_g, mad: float) -> Dict:
    """Use the identity transform when SURF fails on a near-identical pair.

    Feature registration needs texture; blank/low-contrast PCB scans have too
    few keypoints. If the unregistered pair already agrees within
    ``IDENTITY_FALLBACK_MAX_MAD`` gray levels, the identity transform is the
    correct alignment and is safer than inventing a transform from bad matches.
    """
    model = transform.SimilarityTransform()
    registered, valid = warp_to_ref(mov, model, ref.shape[:2])
    reg_g = to_gray_u8(registered)
    mov_resized = transform.resize(
        mov_g, ref_g.shape, preserve_range=True, anti_aliasing=True
    ).astype(np.uint8)
    _, ssim_map = ssim(ref_g, reg_g, data_range=255, full=True)
    results = {
        "Inliers RMSE (px)": 0.0,
        "SSIM After": float(np.mean(ssim_map[valid])),
        "NCC After": ncc(ref_g[valid], reg_g[valid]),
        "NCC Before": ncc(ref_g, mov_resized),
        "Valid Pixel Ratio": float(valid.mean()),
        "Inlier Ratio (%)": 0.0,
        "Total Matches": 0,
        "Inliers": 0,
        "Identity Fallback": True,
        "Identity Fallback MAD": float(mad),
    }
    return {
        "reference_gray": ref_g,
        "moving_gray": mov_g,
        "aligned_image": registered,
        "aligned_gray": reg_g,
        "homography": model.params,
        "valid_mask": valid,
        "metrics": results,
        "alignment_fallback": "identity_near_identical",
    }


def register_pair(ref, mov, report_path: Optional[Path] = None) -> Dict:
    """Register ``mov`` (test) onto ``ref`` (template) and return the notebook result."""
    ref_g = to_gray_u8(ref)
    mov_g = to_gray_u8(mov)

    try:
        xy_ref, d_ref, _ = detect_surf(ref_g)
        xy_mov, d_mov, _ = detect_surf(mov_g)
        matches = match(d_mov, d_ref)
        if len(matches) < MIN_SAMPLES[TRANSFORM_KIND] + 1:
            raise RuntimeError("Not enough feature matches.")
        src = xy_mov[matches[:, 0]]
        dst = xy_ref[matches[:, 1]]
        model, inliers = estimate(src, dst)
    except RuntimeError:
        mad = near_identical_mad(ref_g, mov_g)
        if mad <= IDENTITY_FALLBACK_MAX_MAD:
            return _identity_fallback(ref, mov, ref_g, mov_g, mad)
        raise

    inlier_ratio = float(inliers.mean() * 100)

    registered, valid = warp_to_ref(mov, model, ref.shape[:2])
    reg_g = to_gray_u8(registered)
    results = evaluate(ref_g, mov_g, reg_g, valid, model, src, dst, inliers)
    results["Inlier Ratio (%)"] = inlier_ratio
    results["Total Matches"] = int(len(matches))
    results["Inliers"] = int(inliers.sum())

    return {
        "reference_gray": ref_g,
        "moving_gray": mov_g,
        "aligned_image": registered,
        "aligned_gray": reg_g,
        "homography": model.params,
        "valid_mask": valid,
        "metrics": results,
    }


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------
def norm_id(value) -> str:
    text = str(value).strip()
    return text.zfill(8) if text.isdigit() else text


def resolve(path_str: str) -> Path:
    path = Path(str(path_str).replace("\\", "/"))
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_test_manifest(path: Path) -> Dict[str, Dict[str, str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows: Dict[str, Dict[str, str]] = {}
    for _, r in df.iterrows():
        rows[norm_id(r["sample_id"])] = {
            "template_path": str(r["template_path"]).replace("\\", "/"),
            "test_path": str(r["test_path"]).replace("\\", "/"),
            "annotation_path": str(r["annotation_path"]).replace("\\", "/"),
        }
    return rows


def group_test_ids(cnn_manifest: Path, split: str = "group_test") -> List[str]:
    df = pd.read_csv(cnn_manifest, dtype=str, keep_default_na=False)
    sub = df[df["split"] == split]
    return sorted({norm_id(v) for v in sub["sample_id"].unique()})


def save_sample(out_dir: Path, sid: str, group: str, result: Dict) -> None:
    folder = out_dir / sid
    folder.mkdir(parents=True, exist_ok=True)

    aligned = result["aligned_image"]
    valid = result["valid_mask"]
    homography = result["homography"]

    # npz is the primary format consumed by evaluate_morph.
    np.savez_compressed(
        folder / "registration_data.npz",
        reference_gray=result["reference_gray"],
        moving_gray=result["moving_gray"],
        aligned_image=aligned,
        aligned_gray=result["aligned_gray"],
        valid_mask=valid,
        homography=homography,
        sample_id=str(sid),
        group=str(group),
    )
    np.save(folder / "homography.npy", homography)

    # PNG fallbacks (stored BGR so cv2.imread reconstructs correctly).
    import cv2

    cv2.imwrite(str(folder / "aligned_test.png"), aligned[..., ::-1])
    cv2.imwrite(str(folder / "aligned_test_gray.png"), result["aligned_gray"])
    cv2.imwrite(str(folder / "validity_mask.png"), (valid.astype(np.uint8) * 255))
    with open(folder / "registration_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result["metrics"], fh, indent=2)


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOGGER.addHandler(sh)
    fh = logging.FileHandler(output_dir / "surf_registration.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    LOGGER.addHandler(fh)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch SURF registration for group-disjoint test.")
    p.add_argument("--cnn-manifest", type=Path, default=PROJECT_ROOT / "cnn_crops" / "cnn_manifest_clean.csv")
    p.add_argument("--test-manifest", type=Path, default=PROJECT_ROOT / "test_manifest.csv")
    p.add_argument("--split", default="group_test",
                   help="CNN manifest split to register (group_test, val, train).")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "surf_group_test")
    p.add_argument("--limit", type=int, default=0, help="Max samples (0 = all group-test).")
    p.add_argument("--overwrite", action="store_true", help="Recompute samples that already have outputs.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started = time.time()
    out_dir = args.output_dir.resolve()
    configure_logging(out_dir)

    LOGGER.info("=" * 72)
    LOGGER.info("Batch SURF registration (split=%s)", args.split)
    LOGGER.info("=" * 72)

    if not args.cnn_manifest.is_file():
        raise FileNotFoundError(f"CNN manifest not found: {args.cnn_manifest}")
    if not args.test_manifest.is_file():
        raise FileNotFoundError(f"Test manifest not found: {args.test_manifest}")

    ids = group_test_ids(args.cnn_manifest, args.split)
    if args.limit:
        ids = ids[: args.limit]
    test_rows = load_test_manifest(args.test_manifest)

    missing_manifest = [sid for sid in ids if sid not in test_rows]
    if missing_manifest:
        raise RuntimeError(f"{len(missing_manifest)} {args.split} ids missing from test manifest.")

    LOGGER.info("Samples requested (split=%s): %d", args.split, len(ids))
    LOGGER.info("Output directory: %s", out_dir)

    records: List[Dict] = []
    failures: List[Dict] = []
    processed = 0

    for i, sid in enumerate(ids, start=1):
        folder = out_dir / sid
        if not args.overwrite and (folder / "registration_data.npz").is_file():
            LOGGER.info("[%d/%d] %s already registered (skipped)", i, len(ids), sid)
            with open(folder / "registration_metrics.json", "r", encoding="utf-8") as fh:
                metrics = json.load(fh)
            records.append({"sample_id": sid, "status": "cached", **metrics})
            continue

        row = test_rows[sid]
        tpl_path, test_path = resolve(row["template_path"]), resolve(row["test_path"])
        sample_start = time.time()
        try:
            if not tpl_path.is_file():
                raise FileNotFoundError(f"template missing: {tpl_path}")
            if not test_path.is_file():
                raise FileNotFoundError(f"test image missing: {test_path}")
            ref, _ = load_image(tpl_path)
            mov, _ = load_image(test_path)
            result = register_pair(ref, mov)
            group = next((p for p in tpl_path.parts if p.startswith("group")), "")
            save_sample(out_dir, sid, group, result)
            duration = time.time() - sample_start
            records.append(
                {"sample_id": sid, "status": "ok", "duration_sec": round(duration, 4),
                 **{k: v for k, v in result["metrics"].items()}}
            )
            processed += 1
            LOGGER.info(
                "[%d/%d] %s ok | inliers=%d matches=%d NCC=%.4f SSIM=%.4f | %.2fs",
                i, len(ids), sid, result["metrics"]["Inliers"],
                result["metrics"]["Total Matches"], result["metrics"]["NCC After"],
                result["metrics"]["SSIM After"], duration,
            )
        except Exception as exc:  # noqa: BLE001 - record per-sample failure and continue
            duration = time.time() - sample_start
            failure = {
                "sample_id": sid,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "duration_sec": round(duration, 4),
            }
            failures.append(failure)
            LOGGER.error("[%d/%d] %s FAILED: %s", i, len(ids), sid, exc)

    total_duration = time.time() - started
    pd.DataFrame(records).to_csv(out_dir / "surf_metrics.csv", index=False)
    pd.DataFrame(failures).to_csv(out_dir / "surf_failures.csv", index=False)

    summary = {
        "stage": "surf_registration_group_test",
        "output_dir": str(out_dir),
        "requested": len(ids),
        "registered_ok": len(records),
        "registered_this_run": processed,
        "failed": len(failures),
        "failed_sample_ids": [f["sample_id"] for f in failures],
        "coverage": (len(records) / len(ids)) if ids else 0.0,
        "all_samples_registered": len(records) == len(ids) and not failures,
        "total_duration_sec": round(total_duration, 3),
        "mean_duration_sec": round(
            float(np.mean([r["duration_sec"] for r in records if "duration_sec" in r]))
            if any("duration_sec" in r for r in records) else 0.0, 4),
        "config": {
            "surf_threshold": SURF_THRESHOLD,
            "max_points": MAX_POINTS,
            "match_ratio": MATCH_RATIO,
            "transform_kind": TRANSFORM_KIND,
            "ransac_residual": RANSAC_RESIDUAL,
            "ransac_trials": RANSAC_TRIALS,
        },
        "outputs": {
            "surf_metrics": str(out_dir / "surf_metrics.csv"),
            "surf_failures": str(out_dir / "surf_failures.csv"),
            "surf_registration_log": str(out_dir / "surf_registration.log"),
        },
    }
    with open(out_dir / "surf_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    LOGGER.info("-" * 72)
    LOGGER.info("Registered ok: %d / %d", len(records), len(ids))
    LOGGER.info("Failed: %d", len(failures))
    LOGGER.info("Total duration: %.1fs", total_duration)
    LOGGER.info("Summary: %s", out_dir / "surf_summary.json")
    LOGGER.info("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
