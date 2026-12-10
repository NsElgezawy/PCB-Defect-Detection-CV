"""Evaluate the full CNN + Morphology hybrid pipeline on the group-disjoint test set.

Compares morphology-only, CNN-on-morphology-candidates, and final hybrid
predictions against PCBData ground truth, computes detection P/R/F1, mAP with
documented IoU thresholds, classification metrics/confusion matrix, per-class
metrics, and inference time. Writes metrics, tables, confusion matrices and the
Markdown report.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __package__ in {None, ""}:
    __package__ = "src"

from .morphological_detector import CLASS_NAMES, parse_annotations  # noqa: E402
from .evaluate_morph import box_iou  # noqa: E402

CNN_TO_GT_ID = {
    "open": 1,
    "short": 2,
    "mousebite": 3,
    "spur": 4,
    "copper": 5,
    "pin-hole": 6,
}
GT_LABELS = [0, 1, 2, 3, 4, 5, 6]
GT_LABEL_NAMES = ["no_defect", "open", "short", "mousebite", "spur", "copper", "pin-hole"]
IOUS = [0.3, 0.5, 0.75]
AP_IOUS = [0.3] + [round(0.5 + 0.05 * i, 2) for i in range(10)]


def norm_id(value) -> str:
    text = str(value).strip()
    return text.zfill(8) if text.isdigit() else text


def resolve(path_str: str) -> Path:
    p = Path(str(path_str).replace("\\", "/"))
    return p if p.is_absolute() else PROJECT_ROOT / p


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def match_image(gt: List[Dict], preds: List[Dict], thr: float):
    """Greedy 1-1 matching, highest-score predictions first."""
    order = sorted(range(len(preds)), key=lambda i: preds[i]["score"], reverse=True)
    used_gt: set = set()
    matches: List[Dict] = []
    unmatched_pred: List[int] = []
    for pi in order:
        p = preds[pi]
        best_i, best_iou = -1, thr
        for gi, g in enumerate(gt):
            if gi in used_gt:
                continue
            v = iou_xyxy(p["box"], g["box"])
            if v >= best_iou:
                best_iou, best_i = v, gi
        if best_i >= 0:
            used_gt.add(best_i)
            matches.append({"pred_idx": pi, "gt_idx": best_i, "iou": best_iou})
        else:
            unmatched_pred.append(pi)
    unmatched_gt = [gi for gi in range(len(gt)) if gi not in used_gt]
    return matches, unmatched_pred, unmatched_gt


def detection_metrics(gt_by: Dict[str, List[Dict]], preds_by: Dict[str, List[Dict]], thr: float) -> Dict:
    tp = fp = fn = 0
    for sid in gt_by:
        matches, up, ug = match_image(gt_by[sid], preds_by.get(sid, []), thr)
        tp += len(matches)
        fp += len(up)
        fn += len(ug)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"iou": thr, "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def per_class_detection(gt_by, preds_by, thr: float) -> List[Dict]:
    rows = []
    for cid in range(1, 7):
        tp = fp = fn = 0
        for sid in gt_by:
            gt_c = [g for g in gt_by[sid] if g["class_id"] == cid]
            pr_c = [p for p in preds_by.get(sid, []) if p["class_id"] == cid]
            matches, up, ug = match_image(gt_c, pr_c, thr)
            tp += len(matches)
            fp += len(up)
            fn += len(ug)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({"class_id": cid, "class_name": CLASS_NAMES[cid],
                     "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                     "precision": precision, "recall": recall, "f1": f1})
    return rows


def classification_from_matches(gt_by, preds_by, thr: float) -> Dict:
    y_true: List[int] = []
    y_pred: List[int] = []
    for sid in gt_by:
        matches, _, _ = match_image(gt_by[sid], preds_by.get(sid, []), thr)
        for m in matches:
            g = gt_by[sid][m["gt_idx"]]
            p = preds_by[sid][m["pred_idx"]]
            y_true.append(int(g["class_id"]))
            y_pred.append(int(p["class_id"]) if p["class_id"] in range(1, 7) else 0)
    return {"y_true": y_true, "y_pred": y_pred}


def confusion_and_per_class(y_true: List[int], y_pred: List[int], out_dir: Path, tag: str) -> Dict:
    from sklearn.metrics import classification_report, confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=GT_LABELS)
    pd.DataFrame(cm, index=GT_LABEL_NAMES, columns=GT_LABEL_NAMES).to_csv(
        out_dir / f"confusion_matrix_{tag}.csv"
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    for matrix, name, title in [
        (cm, f"confusion_matrix_{tag}.png", f"{tag} confusion matrix (counts)"),
        (cm_norm, f"confusion_matrix_{tag}_normalized.png", f"{tag} confusion matrix (row-normalized)"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(len(GT_LABEL_NAMES)), yticks=np.arange(len(GT_LABEL_NAMES)),
               xticklabels=GT_LABEL_NAMES, yticklabels=GT_LABEL_NAMES,
               xlabel="Predicted", ylabel="Ground truth", title=title)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                txt = f"{val:.2f}" if matrix is cm_norm else f"{int(val)}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="white" if val > (matrix.max() / 2 if matrix.max() else 0.5) else "black")
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150, bbox_inches="tight")
        plt.close(fig)

    labels_present = [c for c in range(1, 7) if c in set(y_true)]
    report = classification_report(
        y_true, y_pred, labels=labels_present,
        target_names=[CLASS_NAMES[c] for c in labels_present],
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(out_dir / f"classification_report_{tag}.csv")
    accuracy = float(np.mean(np.asarray(y_true) == np.asarray(y_pred))) if y_true else 0.0
    return {"accuracy": accuracy, "num_matched": len(y_true),
            "confusion_matrix": cm.tolist(), "per_class_report": report}


def compute_ap(gt_by, preds_by, class_id: int, thr: float) -> Tuple[Optional[float], int, int]:
    total_gt = sum(1 for sid in gt_by for g in gt_by[sid] if g["class_id"] == class_id)
    items = []
    for sid in preds_by:
        for p in preds_by[sid]:
            if p["class_id"] == class_id:
                items.append((p["score"], sid, p["box"]))
    items.sort(key=lambda x: -x[0])

    used = {sid: set() for sid in gt_by}
    tp_flags, fp_flags = [], []
    for score, sid, box in items:
        gts = [g for g in gt_by[sid] if g["class_id"] == class_id]
        best_i, best_iou = -1, thr
        for gi, g in enumerate(gts):
            if gi in used[sid]:
                continue
            v = iou_xyxy(box, g["box"])
            if v >= best_iou:
                best_iou, best_i = v, gi
        if best_i >= 0:
            used[sid].add(best_i)
            tp_flags.append(1); fp_flags.append(0)
        else:
            tp_flags.append(0); fp_flags.append(1)

    if total_gt == 0:
        return None, 0, len(items)
    tp = np.cumsum(tp_flags); fp = np.cumsum(fp_flags)
    recall = tp / total_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, total_gt, len(items)


def map_metrics(gt_by, preds_by, ious: Sequence[float]) -> Dict:
    per_thr = {}
    for thr in ious:
        ap_by_class = {}
        for cid in range(1, 7):
            ap, support, n_pred = compute_ap(gt_by, preds_by, cid, thr)
            ap_by_class[CLASS_NAMES[cid]] = {
                "ap": ap, "support": support, "num_predictions": n_pred
            }
        valid = [v["ap"] for v in ap_by_class.values() if v["ap"] is not None]
        per_thr[f"{thr:.2f}"] = {
            "mAP": float(np.mean(valid)) if valid else 0.0,
            "per_class": ap_by_class,
        }
    map_30 = per_thr.get("0.30", {}).get("mAP", 0.0)
    map_50 = per_thr["0.50"]["mAP"]
    strict = [v["mAP"] for k, v in per_thr.items() if float(k) >= 0.5 - 1e-9]
    map_5095 = float(np.mean(strict)) if strict else 0.0
    return {"map_30": map_30, "map_50": map_50, "map_50_95": map_5095,
            "per_iou": per_thr, "ap_ious": list(ious)}


def pr_curves(gt_by, preds_by, thr: float, classes: Sequence[int], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for cid in classes:
        total_gt = sum(1 for sid in gt_by for g in gt_by[sid] if g["class_id"] == cid)
        items = [(p["score"], sid, p["box"]) for sid in preds_by for p in preds_by[sid] if p["class_id"] == cid]
        items.sort(key=lambda x: -x[0])
        used = {sid: set() for sid in gt_by}
        tp_flags, fp_flags = [], []
        for score, sid, box in items:
            gts = [g for g in gt_by[sid] if g["class_id"] == cid]
            best_i, best_iou = -1, thr
            for gi, g in enumerate(gts):
                if gi in used[sid]:
                    continue
                v = iou_xyxy(box, g["box"])
                if v >= best_iou:
                    best_iou, best_i = v, gi
            if best_i >= 0:
                used[sid].add(best_i); tp_flags.append(1); fp_flags.append(0)
            else:
                tp_flags.append(0); fp_flags.append(1)
        if total_gt == 0 or not tp_flags:
            continue
        tp = np.cumsum(tp_flags); fp = np.cumsum(fp_flags)
        recall = tp / total_gt
        precision = tp / np.maximum(tp + fp, 1e-9)
        ax.plot(np.concatenate(([0.0], recall, [1.0])),
                np.concatenate(([1.0], precision, [0.0])),
                label=f"{CLASS_NAMES[cid]}")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall @ IoU {thr:.2f}",
           xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_group_test_ids(cnn_manifest: Path, split: str = "group_test") -> List[str]:
    df = pd.read_csv(cnn_manifest, dtype=str, keep_default_na=False)
    sub = df[df["split"] == split]
    return sorted({norm_id(v) for v in sub["sample_id"].unique()})


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate hybrid pipeline on group-disjoint test.")
    parser.add_argument("--cnn-manifest", type=Path, default=PROJECT_ROOT / "cnn_crops" / "cnn_manifest_clean.csv")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "test_manifest.csv",
                        help="Manifest with sample paths/annotations (test_manifest or trainval_manifest).")
    parser.add_argument("--split", default="group_test",
                        help="CNN manifest split to evaluate (group_test, val, train).")
    parser.add_argument("--surf-dir", type=Path, default=PROJECT_ROOT / "outputs" / "surf_group_test")
    parser.add_argument("--morph-dir", type=Path, default=PROJECT_ROOT / "outputs" / "morph_group_test")
    parser.add_argument("--hybrid-dir", type=Path, default=PROJECT_ROOT / "outputs" / "hybrid_group_test")
    parser.add_argument("--cnn-eval-metrics", type=Path,
                        default=PROJECT_ROOT / "outputs" / "cnn" / "test_metrics.json")
    parser.add_argument("--report", type=Path,
                        default=PROJECT_ROOT / "reports" / "HYBRID_PIPELINE_EVALUATION_REPORT.md")
    args = parser.parse_args(argv)
    started = time.time()

    eval_dir = args.hybrid_dir / "evaluation"
    morph_eval_dir = args.morph_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    morph_eval_dir.mkdir(parents=True, exist_ok=True)

    ids = load_group_test_ids(args.cnn_manifest, args.split)
    test_manifest = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    tmap = {norm_id(r["sample_id"]): r for _, r in test_manifest.iterrows()}

    surf_summary = json.load(open(args.surf_dir / "surf_summary.json", encoding="utf-8"))
    if (args.morph_dir / "metrics.json").is_file():
        morph_metrics = json.load(open(args.morph_dir / "metrics.json", encoding="utf-8"))
    else:
        morph_metrics = {}
    if (args.morph_dir / "timing.json").is_file():
        morph_timing = json.load(open(args.morph_dir / "timing.json", encoding="utf-8"))
    else:
        morph_timing = {"morphology_duration_sec": 0.0, "candidate_generation_duration_sec": 0.0}
    cand_csv = args.morph_dir / "candidates.csv"
    if (args.morph_dir / "candidate_generation_summary.json").is_file():
        cand_summary = json.load(open(args.morph_dir / "candidate_generation_summary.json", encoding="utf-8"))
    elif cand_csv.is_file():
        _c = pd.read_csv(cand_csv, dtype=str, keep_default_na=False)
        cand_summary = {
            "images_with_candidates": int(_c["image_id"].nunique()),
            "images_in_detections": int(len(ids)),
            "images_missing_source": 0,
            "skipped_detections": 0,
        }
    else:
        cand_summary = {"images_with_candidates": 0, "images_in_detections": len(ids),
                        "images_missing_source": 0, "skipped_detections": 0}
    detections = json.load(open(args.morph_dir / "detections.json", encoding="utf-8"))
    integ_summary = json.load(open(args.hybrid_dir / "integration_summary.json", encoding="utf-8"))
    preds_df = pd.read_csv(args.hybrid_dir / "candidate_predictions.csv")

    cnn_eval = None
    if args.cnn_eval_metrics.is_file():
        cnn_eval = json.load(open(args.cnn_eval_metrics, encoding="utf-8"))

    gt_by: Dict[str, List[Dict]] = {}
    missing_gt: List[str] = []
    for sid in ids:
        row = tmap.get(sid)
        if row is None:
            missing_gt.append(sid)
            gt_by[sid] = []
            continue
        ann = resolve(row["annotation_path"])
        if not ann.is_file():
            missing_gt.append(sid)
            gt_by[sid] = []
            continue
        gt_by[sid] = [
            {"box": (int(b.x1), int(b.y1), int(b.x2), int(b.y2)), "class_id": int(b.class_id)}
            for b in parse_annotations(ann)
        ]

    # Morphology-only predictions.
    morph_by: Dict[str, List[Dict]] = {}
    for sid in ids:
        preds = []
        for d in detections.get(sid, []) or []:
            box = d.get("box") or []
            if len(box) != 4:
                continue
            cid = d.get("class_id")
            cid = int(cid) if cid in range(1, 7) else None
            preds.append({"box": tuple(int(v) for v in box), "class_id": cid,
                          "score": float(d.get("score", 0.0))})
        morph_by[sid] = preds

    # Hybrid candidate predictions.
    preds_df["image_id"] = preds_df["image_id"].astype(str).map(norm_id)
    hybrid_all: Dict[str, List[Dict]] = {sid: [] for sid in ids}
    hybrid_final: Dict[str, List[Dict]] = {sid: [] for sid in ids}
    for _, r in preds_df.iterrows():
        sid = norm_id(r["image_id"])
        if sid not in hybrid_all:
            continue
        box = (int(r["bbox_x1"]), int(r["bbox_y1"]), int(r["bbox_x2"]), int(r["bbox_y2"]))
        cnn_class = str(r["cnn_predicted_class"])
        cnn_cid = CNN_TO_GT_ID.get(cnn_class)
        final_class = str(r.get("final_class", "") or "").strip().lower() or cnn_class
        final_cid = CNN_TO_GT_ID.get(final_class, cnn_cid)
        score = float(r["cnn_confidence"])
        accepted = str(r["accepted"]).strip().lower() in {"true", "1"}
        hybrid_all[sid].append({"box": box, "class_id": cnn_cid, "score": score,
                                "status": str(r["status"]), "cnn_class": cnn_class})
        if accepted:
            hybrid_final[sid].append({"box": box, "class_id": final_cid, "score": score})

    # ---- Detection metrics at multiple IoU thresholds ----
    pipelines = {"morphology": morph_by, "cnn_on_candidates": hybrid_all, "hybrid_final": hybrid_final}
    det_results = {
        name: {f"{thr:.2f}": detection_metrics(gt_by, preds, thr) for thr in IOUS}
        for name, preds in pipelines.items()
    }

    per_class_rows = []
    for name, preds in pipelines.items():
        for thr in (0.3, 0.5):
            for row in per_class_detection(gt_by, preds, thr):
                per_class_rows.append({"pipeline": name, "iou": thr, **row})
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(eval_dir / "per_class_detection_metrics.csv", index=False)
    per_class_df[(per_class_df["pipeline"] == "morphology") & (per_class_df["iou"] == 0.3)].to_csv(
        morph_eval_dir / "per_class_detection_metrics.csv", index=False
    )

    # ---- Classification (on class-agnostic matches; native IoU 0.3 and strict 0.5) ----
    classification = {}
    classification_strict = {}
    for name, preds in pipelines.items():
        res = classification_from_matches(gt_by, preds, 0.3)
        classification[name] = confusion_and_per_class(
            res["y_true"], res["y_pred"], eval_dir, f"{name}_iou0.3"
        )
        res5 = classification_from_matches(gt_by, preds, 0.5)
        classification_strict[name] = confusion_and_per_class(
            res5["y_true"], res5["y_pred"], eval_dir, f"{name}_iou0.5"
        )

    # ---- mAP ----
    map_results = {name: map_metrics(gt_by, preds, AP_IOUS) for name, preds in pipelines.items()}
    pr_curves(gt_by, hybrid_final, 0.5, range(1, 7), eval_dir / "pr_curves_hybrid_iou0.5.png")
    pr_curves(gt_by, morph_by, 0.5, range(1, 7), morph_eval_dir / "pr_curves_morph_iou0.5.png")
    with open(eval_dir / "ap_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(map_results, fh, indent=2)

    # ---- Per-image metrics (hybrid final) ----
    per_image_rows = []
    for sid in ids:
        matches, up, ug = match_image(gt_by[sid], hybrid_final[sid], 0.5)
        correct = sum(
            1 for m in matches
            if hybrid_final[sid][m["pred_idx"]]["class_id"] == gt_by[sid][m["gt_idx"]]["class_id"]
        )
        n_cand = len(hybrid_all[sid])
        n_acc = len(hybrid_final[sid])
        statuses = [p["status"] for p in hybrid_all[sid]]
        per_image_rows.append({
            "image_id": sid,
            "gt_defects": len(gt_by[sid]),
            "morph_detections": len(morph_by[sid]),
            "hybrid_candidates": n_cand,
            "hybrid_accepted": n_acc,
            "hybrid_rejected_no_defect": statuses.count("rejected"),
            "hybrid_low_confidence": statuses.count("low_confidence"),
            "tp_iou0.5": len(matches),
            "fp_iou0.5": len(up),
            "fn_iou0.5": len(ug),
            "matched_class_correct": correct,
        })
    per_image_df = pd.DataFrame(per_image_rows)
    per_image_df.to_csv(eval_dir / "per_image_metrics.csv", index=False)

    # ---- Flat prediction/GT exports ----
    gt_flat = [{"image_id": sid, "class_id": g["class_id"], "class_name": CLASS_NAMES[g["class_id"]],
                "box": list(g["box"])} for sid in ids for g in gt_by[sid]]
    pd.DataFrame(gt_flat).to_csv(eval_dir / "gt_boxes.csv", index=False)
    final_flat = [{"image_id": sid, "class_id": p["class_id"],
                   "class_name": CLASS_NAMES[p["class_id"]],
                   "confidence": p["score"], "box": list(p["box"])}
                  for sid in ids for p in hybrid_final[sid]]
    pd.DataFrame(final_flat).to_csv(eval_dir / "final_detections_flat.csv", index=False)
    preds_df.to_csv(eval_dir / "hybrid_all_candidates.csv", index=False)

    # ---- Metrics JSON ----
    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": f"split:{args.split}",
        "requested_images": len(ids),
        "images_with_gt": len(ids) - len(missing_gt),
        "missing_gt_images": missing_gt,
        "gt_defects": int(sum(len(v) for v in gt_by.values())),
        "detection_by_iou": det_results,
        "classification_primary_iou0.30": {
            name: {k: v for k, v in c.items() if k != "confusion_matrix"}
            for name, c in classification.items()
        },
        "classification_iou0.50": {
            name: {k: v for k, v in c.items() if k != "confusion_matrix"}
            for name, c in classification_strict.items()
        },
        "map": map_results,
        "integration": {
            "confidence_threshold": integ_summary.get("confidence_threshold"),
            "fusion_enabled": integ_summary.get("fusion_enabled"),
            "fusion_config": integ_summary.get("fusion_config"),
            "fusion_rule_counts": integ_summary.get("fusion_rule_counts"),
            "accepted": integ_summary.get("accepted"),
            "rejected": integ_summary.get("rejected"),
            "low_confidence": integ_summary.get("low_confidence"),
        },
        "evaluation_duration_sec": round(time.time() - started, 3),
    }
    with open(eval_dir / "metrics_hybrid.json", "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    # Write morphology multi-IoU detection metrics too.
    with open(morph_eval_dir / "detection_metrics_at_iou.json", "w", encoding="utf-8") as fh:
        json.dump({
            "morphology": det_results["morphology"],
            "cnn_on_candidates": det_results["cnn_on_candidates"],
            "morphology_map": map_results["morphology"],
            "evaluate_morph_metrics_json": str(args.morph_dir / "metrics.json"),
            "evaluate_morph_iou": 0.3,
            "evaluate_morph_overall": {
                k: morph_metrics.get(k) for k in
                ("images", "tp", "fp", "fn", "precision", "recall", "f1",
                 "class_accuracy_on_matched", "skipped")
            },
        }, fh, indent=2)

    # ---- Comparisons / timing / coverage ----
    def pct(x):
        return f"{100.0 * x:.2f}%"

    d_morph3 = det_results["morphology"]["0.30"]
    d_morph5 = det_results["morphology"]["0.50"]
    d_hyb3 = det_results["hybrid_final"]["0.30"]
    d_hyb5 = det_results["hybrid_final"]["0.50"]
    d_hyb75 = det_results["hybrid_final"]["0.75"]
    d_cnn5 = det_results["cnn_on_candidates"]["0.50"]
    cls_morph = classification["morphology"]
    cls_cnn = classification["cnn_on_candidates"]
    cls_hyb = classification["hybrid_final"]
    cls_morph5 = classification_strict["morphology"]
    cls_cnn5 = classification_strict["cnn_on_candidates"]
    cls_hyb5 = classification_strict["hybrid_final"]
    map_morph = map_results["morphology"]
    map_cnn = map_results["cnn_on_candidates"]
    map_hyb = map_results["hybrid_final"]

    accepted = int(integ_summary["accepted"])
    rejected = int(integ_summary["rejected"])
    low_conf = int(integ_summary["low_confidence"])
    candidates = int(integ_summary["num_candidates"])
    hybrid_images = int(integ_summary["num_images"])

    surf_total = float(surf_summary["total_duration_sec"])
    morph_total = float(morph_timing["morphology_duration_sec"])
    cand_total = float(morph_timing["candidate_generation_duration_sec"])
    cnn_infer = float(integ_summary.get("inference_duration_sec", 0.0))
    integ_total = float(integ_summary.get("total_duration_sec", 0.0))
    eval_dur = time.time() - started
    end_to_end = surf_total + morph_total + cand_total + integ_total

    # ---- Markdown report ----
    report: List[str] = []
    report.append(f"# Hybrid Pipeline Evaluation Report ({args.split})")
    report.append("")
    report.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    report.append("")
    report.append("## 1. Scope and coverage")
    report.append("")
    report.append(f"- Requested `{args.split}` images: **{len(ids)}**")
    report.append(f"- SURF registered successfully: **{surf_summary['registered_ok']}** / {surf_summary['requested']}"
                  f" (coverage {pct(surf_summary['coverage'])})")
    report.append(f"- SURF failures: **{surf_summary['failed']}**"
                  + (f" -> {surf_summary['failed_sample_ids']}" if surf_summary['failed'] else ""))
    report.append(f"- Morphology processed images: **{morph_metrics.get('images')}**"
                  f" (skipped incomplete SURF: {morph_metrics.get('skipped', 0)})")
    report.append(f"- Images with morphology candidates: **{cand_summary['images_with_candidates']}**"
                  f" / {cand_summary['images_in_detections']}")
    report.append(f"- Hybrid candidates (all recorded): **{candidates}** across **{hybrid_images}** images")
    report.append(f"- Hybrid accepted / rejected(no_defect) / low_confidence: "
                  f"**{accepted} / {rejected} / {low_conf}**")
    report.append(f"- Ground-truth defects evaluated: **{metrics_payload['gt_defects']}**"
                  f" over {metrics_payload['images_with_gt']} images")
    if missing_gt:
        report.append(f"- Images missing GT: **{len(missing_gt)}** -> {missing_gt[:20]}")
    full = (
        surf_summary["failed"] == 0
        and morph_metrics.get("images") == len(ids)
        and not missing_gt
        and int(integ_summary["num_candidates"]) == len(preds_df)
    )
    report.append("")
    status_text = f"FULL (all {args.split} images processed)" if full else "PARTIAL - see failures above"
    report.append(
        f"> **Coverage status: {status_text}** — SURF {surf_summary['registered_ok']}/{len(ids)}, "
        f"morphology {morph_metrics.get('images')}/{len(ids)}, hybrid {hybrid_images}/{len(ids)} images."
    )
    report.append("")
    report.append("## 2. Pipeline configuration")
    report.append("")
    cfg = surf_summary["config"]
    report.append(f"- SURF: threshold={cfg['surf_threshold']}, max_points={cfg['max_points']}, "
                  f"ratio={cfg['match_ratio']}, transform={cfg['transform_kind']}, "
                  f"RANSAC residual={cfg['ransac_residual']}, trials={cfg['ransac_trials']}")
    report.append(f"- Morphology: threshold=binary/{morph_metrics.get('config', {}).get('diff_threshold')}, "
                  f"min_area={morph_metrics.get('config', {}).get('min_area')}, "
                  f"max_area={morph_metrics.get('config', {}).get('max_area')}, "
                  f"morph_method={morph_metrics.get('config', {}).get('morph_method')}, "
                  f"classifier={morph_metrics.get('config', {}).get('classifier')}")
    report.append(f"- CNN: `outputs/cnn/best_model.pth` (epoch {integ_summary.get('checkpoint_epoch')}, "
                  f"SHA256 `{integ_summary.get('checkpoint_sha256')}`)")
    report.append(f"- Decision: confidence threshold **{integ_summary.get('confidence_threshold')}**; "
                  f"`no_defect` -> rejected; below threshold -> low_confidence; else accepted")
    report.append(f"- Test-time augmentation: **{integ_summary.get('tta', 'none')}** "
                  "(dihedral probability averaging; `none` = single view)")
    fusion_cfg = integ_summary.get("fusion_config")
    if integ_summary.get("fusion_enabled") and fusion_cfg:
        report.append(f"- Morphology specialist fusion: **enabled** `{fusion_cfg}`; "
                      f"override counts: {integ_summary.get('fusion_rule_counts')}")
    else:
        report.append("- Morphology specialist fusion: disabled (pure CNN argmax)")
    report.append(f"- Device: {integ_summary.get('device')} (CUDA available: {integ_summary.get('cuda_available')})")
    report.append("")
    report.append("## 3. Detection results (class-agnostic, greedy 1-1 matching)")
    report.append("")
    report.append("| Pipeline | IoU | TP | FP | FN | Precision | Recall | F1 |")
    report.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for name in ("morphology", "cnn_on_candidates", "hybrid_final"):
        for thr in IOUS:
            m = det_results[name][f"{thr:.2f}"]
            report.append(f"| {name} | {thr:.2f} | {m['tp']} | {m['fp']} | {m['fn']} | "
                          f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
    report.append("")
    report.append("> IoU thresholds evaluated: 0.30 (morphology's native), 0.50 (PASCAL VOC convention), "
                  "0.75 (strict). `cnn_on_candidates` uses the *same candidate boxes* with raw CNN argmax labels "
                  "and no confidence filtering, to isolate classification gains. `hybrid_final` uses the "
                  "configured confidence threshold, morphology specialist fusion (if enabled) and the "
                  "`no_defect` rejection rule.")
    report.append("")
    report.append("## 4. Detection mAP (AP@IoU, all-point interpolated)")
    report.append("")
    report.append("| Pipeline | mAP@0.30 | mAP@0.50 | mAP@[0.50:0.95] | AP@0.30 by class | AP@0.50 by class |")
    report.append("|---|---:|---:|---:|---|---|")
    for name in ("morphology", "cnn_on_candidates", "hybrid_final"):
        pc3 = map_results[name]["per_iou"]["0.30"]["per_class"]
        pc5 = map_results[name]["per_iou"]["0.50"]["per_class"]
        ap3 = ", ".join(f"{k}={v['ap']:.3f}" for k, v in pc3.items())
        ap5 = ", ".join(f"{k}={v['ap']:.3f}" for k, v in pc5.items())
        report.append(f"| {name} | {map_results[name]['map_30']:.4f} | "
                      f"{map_results[name]['map_50']:.4f} | "
                      f"{map_results[name]['map_50_95']:.4f} | {ap3} | {ap5} |")
    report.append("")
    report.append(f"- mAP@[0.50:0.95] averages AP over IoU = {[t for t in AP_IOUS if t >= 0.5]}.")
    report.append("- AP is computed per class from confidence-ranked predictions matched greedily to "
                  "unused same-class ground-truth boxes in the same image; classes without GT support are "
                  "excluded from the mean.")
    report.append("")
    report.append("## 5. Classification results (on class-agnostic matches)")
    report.append("")
    report.append("| Pipeline | Matched@IoU0.30 | Accuracy@0.30 | Matched@IoU0.50 | Accuracy@0.50 |")
    report.append("|---|---:|---:|---:|---:|")
    for name in ("morphology", "cnn_on_candidates", "hybrid_final"):
        c, c5 = classification[name], classification_strict[name]
        report.append(f"| {name} | {c['num_matched']} | {c['accuracy']:.4f} | "
                      f"{c5['num_matched']} | {c5['accuracy']:.4f} |")
    report.append("")
    report.append("- Confusion matrices for both thresholds are in "
                  f"`{eval_dir / 'confusion_matrix_<pipeline>_iou0.30.png'}` "
                  f"and `{eval_dir / 'confusion_matrix_<pipeline>_iou0.50.png'}`.")
    report.append("")
    if cnn_eval is not None:
        report.append(f"- Standalone CNN crop classification (from `outputs/cnn/test_metrics.json`, "
                      f"ground-truth crops, n={cnn_eval.get('num_samples')}): "
                      f"accuracy **{cnn_eval.get('accuracy'):.4f}**, macro-F1 **{cnn_eval.get('macro_f1'):.4f}**.")
        report.append("")
    report.append("### Per-class detection metrics (class-aware, IoU 0.30, native operating point)")
    report.append("")
    report.append("| Pipeline | Class | Support | TP | FP | FN | Precision | Recall | F1 |")
    report.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("morphology", "cnn_on_candidates", "hybrid_final"):
        sub = per_class_df[(per_class_df["pipeline"] == name) & (per_class_df["iou"] == 0.3)]
        for _, r in sub.iterrows():
            report.append(f"| {name} | {r['class_name']} | {r['support']} | {r['tp']} | {r['fp']} | "
                          f"{r['fn']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |")
    report.append("")
    report.append("## 6. Comparison summary (Morphology-only vs CNN vs Hybrid)")
    report.append("")
    report.append("| Approach | Detection P | Detection R | Detection F1 | mAP@0.30 | mAP@0.50 | Class acc |")
    report.append("|---|---:|---:|---:|---:|---:|---:|")
    rows = [
        ("Morphology-only @IoU0.30 (native)", d_morph3, map_morph, cls_morph),
        ("Morphology-only @IoU0.50", d_morph5, map_morph, cls_morph5),
        ("CNN on morphology boxes (no threshold) @IoU0.30", det_results["cnn_on_candidates"]["0.30"], map_cnn, cls_cnn),
        ("CNN on morphology boxes (no threshold) @IoU0.50", d_cnn5, map_cnn, cls_cnn5),
        ("Hybrid final @IoU0.30", d_hyb3, map_hyb, cls_hyb),
        ("Hybrid final @IoU0.50", d_hyb5, map_hyb, cls_hyb5),
    ]
    for label, det, mp, cls in rows:
        report.append(f"| {label} | {det['precision']:.4f} | {det['recall']:.4f} | {det['f1']:.4f} | "
                      f"{mp['map_30']:.4f} | {mp['map_50']:.4f} | {cls['accuracy']:.4f} |")
    report.append("")
    report.append(
        f"Interpretation (class-agnostic detection vs class-aware labels): at IoU 0.30 the hybrid "
        f"decision stage changes detection F1 {d_morph3['f1']:.4f} -> {d_hyb3['f1']:.4f}, "
        f"precision {d_morph3['precision']:.4f} -> {d_hyb3['precision']:.4f} and recall "
        f"{d_morph3['recall']:.4f} -> {d_hyb3['recall']:.4f}; matched-box class accuracy is "
        f"{cls_morph['accuracy']:.4f} for morphology-only vs {cls_hyb['accuracy']:.4f} for the "
        "hybrid final set. These detection numbers are class-agnostic (a box matched to any GT class "
        "counts as a TP), while the per-class table and mAP are class-aware; they are not the same metric."
    )
    report.append(
        "Class-aware mAP reflects label assignment as well as box quality: moving boxes between classes "
        "changes per-class AP even when class-agnostic F1 is unchanged. Standalone CNN accuracy is "
        "measured on GT-defined crops and is therefore optimistic relative to morphology candidate crops."
    )
    report.append("")
    report.append("## 7. Inference / processing time")
    report.append("")
    report.append("| Stage | Time (s) |")
    report.append("|---|---:|")
    report.append(f"| SURF registration (all samples) | {surf_total:.2f} |")
    report.append(f"| Morphology detection | {morph_total:.2f} |")
    report.append(f"| Candidate crop generation | {cand_total:.2f} |")
    report.append(f"| CNN inference ({candidates} candidates) | {cnn_infer:.2f} |")
    report.append(f"| Hybrid integration stage (total) | {integ_total:.2f} |")
    report.append(f"| Evaluation/reporting | {eval_dur:.2f} |")
    report.append(f"| **End-to-end pipeline (SURF+Mor+CNNCrop+CNN+integration)** | **{end_to_end:.2f}** |")
    report.append("")
    report.append(f"- Mean SURF time per sample: {surf_summary.get('mean_duration_sec')} s")
    report.append("")
    report.append("## 8. Failures and skips")
    report.append("")
    report.append(f"- SURF failures ({surf_summary['failed']}): "
                  f"{surf_summary['failed_sample_ids'] if surf_summary['failed'] else 'none'}")
    report.append(f"- Morphology skipped incomplete SURF outputs: {morph_metrics.get('skipped', 0)}")
    report.append(f"- Candidate generation: images missing source={cand_summary['images_missing_source']}, "
                  f"skipped detections={cand_summary['skipped_detections']}")
    missing_cand_images = sorted(set(ids) - set(preds_df["image_id"].unique()))
    report.append(f"- Images with no hybrid candidates (no morphology detections): "
                  f"{len(missing_cand_images)}" + (f" (first 20: {missing_cand_images[:20]})" if missing_cand_images else ""))
    report.append(f"- Images missing GT annotations: {len(missing_gt)}")
    report.append("")
    report.append("## 9. Output artifacts")
    report.append("")
    report.append(f"- SURF: `{args.surf_dir}` (per-sample `registration_data.npz`, "
                  "`surf_summary.json`, `surf_metrics.csv`, `surf_failures.csv`, `surf_registration.log`)")
    report.append(f"- Morphology: `{args.morph_dir}` (`detections.json`, `metrics.json`, "
                  "`candidates.csv`, `candidate_crops/`, `comparisons/`, `maps/`, `timing.json`, `evaluation/`)")
    report.append(f"- Hybrid: `{args.hybrid_dir}` (`candidate_predictions.csv`, "
                  "`final_detections.json`, `integration_summary.json`, `integration.log`, `visualizations/`, `evaluation/`)")
    report.append(f"- This report: `{args.report}`")
    report.append("")
    report.append("## 10. Methodology notes")
    report.append("")
    report.append(f"- Only the `{args.split}` images (CNN manifest) are used; "
                  "Train/Validation and the remaining official test images are excluded.")
    report.append("- Detection P/R/F1 use greedy 1-1 IoU matching (highest confidence first); the hybrid "
                  "final set contains only accepted detections (no_defect rejected, low-confidence withheld).")
    report.append("- Ground truth comes from PCBData `.txt` annotations in the original test-image frame; "
                  "morphology boxes are mapped back through the inverse SURF homography before evaluation.")
    report.append("- Ground-truth boxes include padding around each defect while the morphological detector "
                  "returns tight defect-region boxes, so IoU 0.30 is the detector's native operating point "
                  "(the setting used by the existing morphology evaluation). IoU 0.50 (VOC) and 0.75 (strict) "
                  "are reported for context and are harsher on tight boxes; this is why mAP@0.50 is low even "
                  "when a detection is practically correct.")
    report.append("- The CNN checkpoint was loaded read-only and never retrained or modified.")
    report.append("")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report), encoding="utf-8")

    print("\n".join([
        f"Requested images: {len(ids)}",
        f"SURF ok/failed: {surf_summary['registered_ok']}/{surf_summary['failed']}",
        f"Morphology images/skipped: {morph_metrics.get('images')}/{morph_metrics.get('skipped', 0)}",
        f"Candidates/accepted/rejected/low_conf: {candidates}/{accepted}/{rejected}/{low_conf}",
        f"Hybrid @IoU0.50 P/R/F1: {d_hyb5['precision']:.4f}/{d_hyb5['recall']:.4f}/{d_hyb5['f1']:.4f}",
        f"Hybrid class accuracy: {cls_hyb['accuracy']:.4f}",
        f"Hybrid mAP@0.50 / mAP@[.5:.95]: {map_hyb['map_50']:.4f} / {map_hyb['map_50_95']:.4f}",
        f"Report: {args.report}",
    ]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
