"""Run the morphological detector on SURF-registration outputs and (optionally) score it.

Input (from the SURF notebook): `surf_outputs/` (single export) or `surf_outputs/<sample_id>/`
    registration_data.npz  -> reference_gray, moving_gray, aligned_image, valid_mask, homography
    (or aligned_test.png + validity_mask.png + homography.npy)
Optional ground truth: --manifest test_manifest.csv (its annotation_path column)

Usage:
    python -m src.evaluate_morph --surf-dir surf_outputs --morph-method tophat
    python -m src.evaluate_morph --surf-dir surf_outputs --morph-method thinning --min-area 10
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .morphological_detector import (
    CLASS_NAMES,
    GT_BOX_COLOR,
    MORPH_METHODS,
    PRED_BOX_COLOR,
    BoundingBox,
    DefectClassifier,
    MorphConfig,
    MorphOp,
    MorphologicalDetector,
    TopologyClassifier,
    class_label,
    draw_boxes,
    list_surf_samples,
    load_manifest,
    load_surf_outputs,
    parse_annotations,
    read_image,
    side_by_side,
    train_classifier,
    transform_boxes,
)


def box_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    union = a.area() + b.area() - inter
    return inter / union if union else 0.0


@dataclass
class MatchResult:
    tp: int
    fp: int
    fn: int
    matched_gt_classes: list[int]
    unmatched_gt_classes: list[int]
    cls_correct: int = 0  # matched boxes whose predicted class equals the GT class
    cls_total: int = 0  # matched boxes that carry a predicted class


def match_predictions(
    gt_boxes: list[BoundingBox],
    pred_boxes: list[BoundingBox],
    iou_threshold: float,
) -> MatchResult:
    """Greedy 1-1 matching: highest-score predictions first."""
    preds = sorted(pred_boxes, key=lambda b: b.score, reverse=True)
    used_gt: set[int] = set()
    matched_gt_classes: list[int] = []
    cls_correct = 0
    cls_total = 0

    for pred in preds:
        best_i = -1
        best_iou = iou_threshold
        for i, gt in enumerate(gt_boxes):
            if i in used_gt:
                continue
            iou = box_iou(pred, gt)
            if iou >= best_iou:
                best_iou = iou
                best_i = i
        if best_i >= 0:
            used_gt.add(best_i)
            class_id = gt_boxes[best_i].class_id
            if class_id is not None:
                matched_gt_classes.append(class_id)
                if pred.class_id is not None:
                    cls_total += 1
                    cls_correct += int(pred.class_id == class_id)

    unmatched_gt_classes = [
        gt.class_id for i, gt in enumerate(gt_boxes) if i not in used_gt and gt.class_id is not None
    ]
    tp = len(used_gt)
    fp = max(0, len(preds) - tp)
    fn = len(gt_boxes) - tp
    return MatchResult(
        tp=tp, fp=fp, fn=fn,
        matched_gt_classes=matched_gt_classes,
        unmatched_gt_classes=unmatched_gt_classes,
        cls_correct=cls_correct, cls_total=cls_total,
    )


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def summarize(results: list[MatchResult]) -> dict:
    tp = sum(r.tp for r in results)
    fp = sum(r.fp for r in results)
    fn = sum(r.fn for r in results)
    precision, recall, f1 = _prf(tp, fp, fn)
    cls_total = sum(r.cls_total for r in results)
    cls_correct = sum(r.cls_correct for r in results)

    per_class: dict[int, dict[str, int]] = {
        class_id: {"tp": 0, "fn": 0} for class_id in CLASS_NAMES
    }
    for result in results:
        for class_id in result.matched_gt_classes:
            per_class[class_id]["tp"] += 1
        for class_id in result.unmatched_gt_classes:
            per_class[class_id]["fn"] += 1

    by_class = {}
    for class_id, counts in per_class.items():
        # Unmatched predictions are not assigned a GT class, so per-class numbers use GT matching only.
        c_tp, c_fn = counts["tp"], counts["fn"]
        c_p, c_r, c_f1 = _prf(c_tp, 0, c_fn)
        by_class[str(class_id)] = {
            "name": class_label(class_id),
            "tp": c_tp,
            "fn": c_fn,
            "support": c_tp + c_fn,
            "recall": round(c_r, 4),
            "precision_matched_only": round(c_p, 4),
            "f1_matched_only": round(c_f1, 4),
        }

    return {
        "images": len(results),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "class_accuracy_on_matched": round(cls_correct / cls_total, 4) if cls_total else None,
        "by_class": by_class,
    }


def save_comparison(
    test_img: np.ndarray,
    gt_boxes: list[BoundingBox] | None,
    pred_boxes: list[BoundingBox],
    out_path: Path,
    title: str,
) -> None:
    """Left: GT (or the plain test image when no GT); right: morphological predictions."""
    if gt_boxes is None:
        left, left_title = draw_boxes(test_img, []), f"{title} test (no GT)"
    else:
        left, left_title = draw_boxes(test_img, gt_boxes, color=GT_BOX_COLOR), f"{title} GT ({len(gt_boxes)})"
    right = draw_boxes(test_img, pred_boxes, color=PRED_BOX_COLOR, show_score=True)
    panel = side_by_side(left, right, left_title=left_title, right_title=f"Morph preds ({len(pred_boxes)})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)


def save_morph_maps(sample_id: str, result, aligned_boxes: list[BoundingBox], out_dir: Path) -> None:
    """Binary defect map, difference image and detected regions (aligned/reference frame)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{sample_id}_diff.png"), result.diff)
    cv2.imwrite(str(out_dir / f"{sample_id}_binary_map.png"), result.mask)
    regions = draw_boxes(result.mask, aligned_boxes, color=PRED_BOX_COLOR, show_score=True)
    cv2.imwrite(str(out_dir / f"{sample_id}_regions.png"), regions)


def build_config(args: argparse.Namespace) -> MorphConfig:
    return MorphConfig(
        alignment="surf",  # inputs are already SURF-registered
        threshold_method=args.threshold,
        binary_threshold=args.diff_threshold,
        morph_method=args.morph_method,
        hat_kernel=args.hat_kernel,
        hitmiss_inner=args.hitmiss_inner,
        hitmiss_outer=args.hitmiss_outer,
        method_dilate=args.method_dilate,
        valid_erode=args.valid_erode,
        diff_tolerance=args.diff_tolerance,
        min_score=args.min_score,
        min_thickness=args.min_thickness,
        min_area=args.min_area,
        max_area=args.max_area,
        min_aspect_ratio=args.min_aspect,
        max_aspect_ratio=args.max_aspect,
        morph_ops=(
            MorphOp("open", kernel_size=args.open_k, shape=args.kernel_shape),
            MorphOp("close", kernel_size=args.close_k, shape=args.kernel_shape),
            MorphOp("dilate", kernel_size=args.dilate_k, shape=args.kernel_shape),
        ),
    )


def load_or_train_classifier(args: argparse.Namespace):
    if args.classifier == "topo":
        print("Classifier: topology rules (polarity + trace connectivity, no training)")
        return TopologyClassifier(copper_dark=not args.copper_light)
    if args.class_model.exists() and not args.retrain_classifier:
        print(f"Classifier: loaded {args.class_model}")
        return DefectClassifier.load(args.class_model)
    if not args.train_manifest.exists():
        print(f"WARNING   : {args.train_manifest} not found and no cached class model -> boxes get no class label")
        return None
    rows = load_manifest(args.train_manifest)
    if args.train_limit:
        rows = rows[: args.train_limit]
    print(f"Classifier: training on {len(rows)} trainval samples ...")
    clf = train_classifier(rows, surf_dir=args.surf_dir)
    clf.save(args.class_model)
    print(f"Classifier: saved {args.class_model}")
    return clf


def registration_check(template: np.ndarray, original: np.ndarray, surf) -> dict:
    """Did SURF help? Mean |reference - test| before (raw) and after registration (valid area)."""
    ref = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template
    raw = original if original.ndim == 2 else cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    ali = surf.aligned_test if surf.aligned_test.ndim == 2 else cv2.cvtColor(surf.aligned_test, cv2.COLOR_BGR2GRAY)
    valid = surf.valid_mask
    if raw.shape != ref.shape or ali.shape != ref.shape:
        return {}
    raw_mad = float(np.abs(ref.astype(np.float32) - raw).mean())
    ali_mad = float(np.abs(ref.astype(np.float32) - ali)[valid].mean())
    H = surf.homography
    return {
        "raw_mad": round(raw_mad, 3),
        "aligned_mad": round(ali_mad, 3),
        "surf_helped": bool(ali_mad < raw_mad),
        "shift_px": [round(float(H[0, 2]), 2), round(float(H[1, 2]), 2)],
        "rotation_deg": round(float(np.degrees(np.arctan2(H[1, 0], H[0, 0]))), 3),
        "scale": round(float(np.hypot(H[0, 0], H[1, 0])), 5),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Morphological PCB defect detection on SURF outputs.")
    parser.add_argument("--surf-dir", type=Path, default=Path("surf_outputs"),
                        help="SURF outputs: surf_dir/registration_data.npz or surf_dir/<sample_id>/")
    parser.add_argument("--manifest", type=Path, default=Path("test_manifest.csv"),
                        help="CSV with annotation_path for scoring against GT (optional)")
    parser.add_argument("--limit", type=int, default=0, help="Max samples; 0 = all SURF samples")
    parser.add_argument("--iou", type=float, default=0.3, help="IoU matching threshold")
    parser.add_argument("--threshold", choices=("otsu", "binary", "adaptive"), default="binary")
    parser.add_argument("--diff-threshold", type=int, default=40)
    parser.add_argument("--min-area", type=int, default=40)
    parser.add_argument("--max-area", type=int, default=8000)
    parser.add_argument("--min-aspect", type=float, default=0.15)
    parser.add_argument("--max-aspect", type=float, default=6.0)
    parser.add_argument("--open-k", type=int, default=3)
    parser.add_argument("--close-k", type=int, default=5)
    parser.add_argument("--dilate-k", type=int, default=3)
    parser.add_argument("--kernel-shape", choices=("rect", "ellipse", "cross"), default="ellipse")
    parser.add_argument("--morph-method", choices=MORPH_METHODS, default="default",
                        help="default = open/close/dilate chain; or tophat | bottomhat | hitmiss | thinning")
    parser.add_argument("--hat-kernel", type=int, default=15, help="Kernel size for tophat/bottomhat")
    parser.add_argument("--hitmiss-inner", type=int, default=3, help="Hit-or-miss foreground core size")
    parser.add_argument("--hitmiss-outer", type=int, default=9, help="Hit-or-miss total element size")
    parser.add_argument("--method-dilate", type=int, default=5, help="Dilate after hitmiss/thinning (0 = off)")
    parser.add_argument("--valid-erode", type=int, default=3,
                        help="Pixels trimmed from the SURF validity mask (warp border)")
    parser.add_argument("--diff-tolerance", type=int, default=2,
                        help="Forgive mis-registration up to N px (0 = plain absdiff)")
    parser.add_argument("--min-score", type=float, default=0.25,
                        help="Drop regions whose mean difference (0..1) is below this")
    parser.add_argument("--min-thickness", type=float, default=1.5,
                        help="Drop regions thinner than this (px, distance transform); kills edge-line FPs")
    parser.add_argument("--classifier", choices=("topo", "bayes"), default="topo",
                        help="topo = rule-based topology classifier; bayes = old trained Naive Bayes")
    parser.add_argument("--copper-light", action="store_true", help="Copper is the bright colour (default: dark)")
    parser.add_argument("--no-classify", action="store_true", help="Skip predicted class labels")
    parser.add_argument("--train-manifest", type=Path, default=Path("trainval_manifest.csv"),
                        help="Trainval manifest used to train the class model")
    parser.add_argument("--class-model", type=Path, default=Path("outputs/morph/class_model.json"),
                        help="Where the trainval-trained class model is cached")
    parser.add_argument("--retrain-classifier", action="store_true", help="Ignore the cached class model")
    parser.add_argument("--train-limit", type=int, default=0, help="Trainval samples for the classifier; 0 = all")
    parser.add_argument("--save-maps", type=int, default=20,
                        help="How many samples get binary defect map / diff / regions images; 0 = all")
    parser.add_argument("--save-vis", type=int, default=20, help="How many GT-vs-pred images to write")
    parser.add_argument("--output", type=Path, default=Path("outputs/morph"))
    return parser.parse_args()


def _print_metrics(metrics: dict) -> None:
    print("\n=== overall ===")
    print(f"images    : {metrics['images']}")
    print(f"TP / FP / FN : {metrics['tp']} / {metrics['fp']} / {metrics['fn']}")
    print(f"precision : {metrics['precision']:.4f}")
    print(f"recall    : {metrics['recall']:.4f}")
    print(f"f1        : {metrics['f1']:.4f}")
    acc = metrics.get("class_accuracy_on_matched")
    if acc is not None:
        print(f"class acc : {acc:.4f}  (predicted class == GT class, matched boxes only)")
    print("\n=== by class (recall of GT defects) ===")
    print(f"{'id':<4} {'name':<10} {'support':>8} {'tp':>6} {'fn':>6} {'recall':>8}")
    for class_id, row in metrics["by_class"].items():
        print(
            f"{class_id:<4} {row['name']:<10} {row['support']:>8} "
            f"{row['tp']:>6} {row['fn']:>6} {row['recall']:>8.4f}"
        )


def main() -> None:
    args = parse_args()
    if not args.surf_dir.exists():
        raise SystemExit(f"SURF outputs folder not found: {args.surf_dir.resolve()} (use --surf-dir)")
    config = build_config(args)
    detector = MorphologicalDetector(config)

    ids = list_surf_samples(args.surf_dir)
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        raise SystemExit(f"No SURF outputs (registration_data.npz) found in {args.surf_dir.resolve()}")

    manifest: dict[str, dict] = {}
    if args.manifest and args.manifest.exists():
        manifest = {row["sample_id"]: row for row in load_manifest(args.manifest)}

    print(f"SURF dir  : {args.surf_dir.resolve()}  ({len(ids)} samples)")
    print(f"GT        : {args.manifest if manifest else 'none (detection only)'}")
    print(f"Threshold : {config.threshold_method}")
    print(f"Morph     : {config.morph_method}")
    classifier = None if args.no_classify else load_or_train_classifier(args)

    vis_dir = args.output / "comparisons"
    maps_dir = args.output / "maps"
    detections: dict[str, list[dict]] = {}
    matches: list[MatchResult] = []
    methods: dict[str, int] = defaultdict(int)
    skipped = 0
    saved_maps = saved_vis = 0
    reg_check: dict[str, dict] = {}

    for i, sid in enumerate(ids):
        surf = load_surf_outputs(args.surf_dir, sid)
        row = manifest.get(sid)
        template = None if surf is None else surf.reference_gray
        if surf is not None and template is None and row and Path(row["template_path"]).is_file():
            template = read_image(row["template_path"])
        original = None if surf is None else surf.moving_gray  # unregistered test image = GT frame
        if surf is not None and original is None and row and Path(row["test_path"]).is_file():
            original = read_image(row["test_path"])
        if surf is None or template is None or original is None:
            print(f"skip {sid}: incomplete SURF outputs")
            skipped += 1
            continue

        result = detector.detect(template, surf.aligned_test, valid_mask=surf.valid_mask)
        reg_check[sid] = registration_check(template, original, surf)
        methods[result.alignment_method] += 1
        aligned_boxes = result.boxes  # aligned (reference) frame
        if classifier is not None:
            aligned_boxes = classifier.predict_boxes(result.aligned_template, surf.aligned_test, aligned_boxes)
        # back onto the original test image (where the GT boxes live)
        pred_boxes = transform_boxes(
            aligned_boxes, np.linalg.inv(surf.homography), original.shape[1], original.shape[0]
        )

        gt_boxes = None
        if row and Path(row["annotation_path"]).is_file():
            gt_boxes = parse_annotations(row["annotation_path"])
            matches.append(match_predictions(gt_boxes, pred_boxes, args.iou))

        detections[sid] = [
            {
                "box": [int(b.x1), int(b.y1), int(b.x2), int(b.y2)],
                "score": round(float(b.score), 4),
                "class_id": b.class_id,
                "class": class_label(b.class_id) if b.class_id is not None else None,
            }
            for b in pred_boxes
        ]
        if args.save_maps == 0 or saved_maps < args.save_maps:
            save_morph_maps(sid, result, aligned_boxes, maps_dir)
            saved_maps += 1
        if args.save_vis == 0 or saved_vis < args.save_vis:
            save_comparison(original, gt_boxes, pred_boxes, vis_dir / f"{sid}.jpg", sid)
            saved_vis += 1
        if (i + 1) % 25 == 0 or (i + 1) == len(ids):
            print(f"processed {i + 1}/{len(ids)}")

    args.output.mkdir(parents=True, exist_ok=True)
    detections_path = args.output / "detections.json"
    detections_path.write_text(json.dumps(detections, indent=2), encoding="utf-8")
    check_path = args.output / "registration_check.json"
    check_path.write_text(json.dumps(reg_check, indent=2), encoding="utf-8")
    checked = [c for c in reg_check.values() if c]
    if checked:
        worse = sum(not c["surf_helped"] for c in checked)
        print(f"\nSURF check: registration made {worse}/{len(checked)} samples WORSE than the raw pair "
              f"(details: {check_path})")
    print(f"\nskipped (incomplete SURF outputs): {skipped}")
    print(f"detections JSON   -> {detections_path.resolve()}")
    print(f"wrote {saved_maps} sets of diff / binary map / regions images -> {maps_dir.resolve()}")
    print(f"wrote {saved_vis} comparison images -> {vis_dir.resolve()}")

    if not matches:
        print("No ground truth matched these samples (check --manifest): metrics not computed.")
        return
    metrics = summarize(matches)
    metrics["samples_without_gt"] = len(detections) - len(matches)
    metrics["skipped"] = skipped
    metrics["config"] = {
        "surf_dir": str(args.surf_dir),
        "valid_erode": config.valid_erode,
        "diff_tolerance": config.diff_tolerance,
        "min_score": config.min_score,
        "threshold_method": config.threshold_method,
        "diff_threshold": config.binary_threshold,
        "morph_method": config.morph_method,
        "hat_kernel": config.hat_kernel,
        "hitmiss": [config.hitmiss_inner, config.hitmiss_outer],
        "method_dilate": config.method_dilate,
        "min_area": config.min_area,
        "min_thickness": config.min_thickness,
        "classifier": args.classifier,
        "max_area": config.max_area,
        "iou": args.iou,
        "morph_ops": [asdict(op) for op in config.morph_ops],
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _print_metrics(metrics)
    print(f"metrics JSON      -> {metrics_path.resolve()}")


if __name__ == "__main__":
    main()