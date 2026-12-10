"""Configurable morphological PCB defect detector (template vs test).

Pipeline:
    1. Optional alignment of the template onto the test image
       (alignment="surf": the test image is already registered to the reference by the
       SURF module; this file then only consumes its outputs)
    2. Absolute difference
    3. Threshold + morphological open/close/dilate
    4. Connected-component / contour boxes with area and aspect-ratio filters

Selectable morphological methods (``MorphConfig.morph_method``):
    default   - the original open/close/dilate chain (``morph_ops``)
    tophat    - white top-hat on both gray images before differencing (small bright details)
    bottomhat - black-hat on both gray images before differencing (small dark details)
    hitmiss   - hit-or-miss on the binary mask (isolated specks / pin-holes), then dilate
    thinning  - skeletonise the binary mask, then dilate so components get a usable area

Usage:
    from src.morphological_detector import MorphConfig, MorphologicalDetector
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Dataset helpers (self-contained: no pcb_data.py needed)
# ---------------------------------------------------------------------------

CLASS_NAMES: dict[int, str] = {
    1: "Open",
    2: "Short",
    3: "Mousebite",
    4: "Spur",
    5: "Copper",
    6: "Pin-hole",
}
VALID_CLASS_IDS = frozenset(CLASS_NAMES)
GT_BOX_COLOR = (0, 0, 255)  # BGR red
PRED_BOX_COLOR = (0, 180, 0)  # BGR green


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in pixel coordinates: [x1, y1, x2, y2]."""

    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int | None = None
    score: float = 1.0

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def clip(self, width: int, height: int) -> BoundingBox:
        return BoundingBox(
            x1=int(np.clip(self.x1, 0, width)),
            y1=int(np.clip(self.y1, 0, height)),
            x2=int(np.clip(self.x2, 0, width)),
            y2=int(np.clip(self.y2, 0, height)),
            class_id=self.class_id,
            score=self.score,
        )

    def is_valid(self, width: int | None = None, height: int | None = None) -> bool:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            return False
        if self.class_id is not None and self.class_id not in VALID_CLASS_IDS:
            return False
        if width is not None and height is not None:
            if self.x1 < 0 or self.y1 < 0 or self.x2 > width or self.y2 > height:
                return False
        return True


def parse_annotations(path: str | Path) -> list[BoundingBox]:
    """Parse a PCBData `.txt` file: `x_min y_min x_max y_max class_id`."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []

    boxes: list[BoundingBox] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if len(parts) != 5:
            raise ValueError(
                f"{path}:{line_no} expected 5 values (x_min y_min x_max y_max class_id), got {line!r}"
            )
        x1, y1, x2, y2, class_id = (int(float(p)) for p in parts)
        boxes.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=class_id, score=1.0))
    return boxes


def read_image(path: str | Path, grayscale: bool = False) -> np.ndarray:
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return image


def class_label(class_id: int | None) -> str:
    if class_id is None:
        return "?"
    return CLASS_NAMES.get(class_id, f"class_{class_id}")


def _box_label(box: BoundingBox, show_score: bool) -> str:
    """Class name plus optional numeric score, e.g. 'Open 0.42'."""
    name = class_label(box.class_id) if box.class_id is not None else "pred"
    return f"{name} {box.score:.2f}" if show_score else name


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def draw_boxes(
    image: np.ndarray,
    boxes: Sequence[BoundingBox],
    color: tuple[int, int, int] = GT_BOX_COLOR,
    thickness: int = 2,
    show_score: bool = False,
) -> np.ndarray:
    """Draw boxes with one combined label each ('Open 0.42') on a filled background.

    Labels sit above the box, fall back to below/inside it near the image border,
    are clamped to the canvas, and are shifted so they do not overlap each other.
    """
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    height, width = canvas.shape[:2]
    font, scale, text_thickness, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1, 2
    placed: list[tuple[int, int, int, int]] = []

    for box in boxes:
        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color, thickness)
        label = _box_label(box, show_score)
        (tw, th), baseline = cv2.getTextSize(label, font, scale, text_thickness)
        lw, lh = tw + 2 * pad, th + baseline + 2 * pad
        lx = int(min(max(box.x1, 0), max(0, width - lw)))

        def clamp_y(y: int) -> int:
            return int(min(max(y, 0), max(0, height - lh)))

        rect = None
        for cand in (box.y1 - lh, box.y2, box.y1):  # above, below, inside-top
            cy = clamp_y(cand)
            r = (lx, cy, lx + lw, cy + lh)
            if not any(_rects_overlap(r, p) for p in placed):
                rect = r
                break
        if rect is None:  # slide down until free, else give up and use the first slot
            cy = clamp_y(box.y1 - lh)
            while cy + lh <= height:
                r = (lx, cy, lx + lw, cy + lh)
                if not any(_rects_overlap(r, p) for p in placed):
                    rect = r
                    break
                cy += lh
            if rect is None:
                cy = clamp_y(box.y1 - lh)
                rect = (lx, cy, lx + lw, cy + lh)
        placed.append(rect)
        x0, y0, x1, y1 = rect
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1)
        cv2.putText(
            canvas, label, (x0 + pad, y0 + pad + th), font, scale, (255, 255, 255),
            text_thickness, cv2.LINE_AA,
        )
    return canvas


def side_by_side(
    left: np.ndarray,
    right: np.ndarray,
    left_title: str = "temp",
    right_title: str = "test",
) -> np.ndarray:
    def _bgr(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img.copy()

    a, b = _bgr(left), _bgr(right)
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    h = a.shape[0]
    gap = np.full((h, 8, 3), 255, dtype=np.uint8)
    panel = np.hstack([a, gap, b])
    header = 28
    canvas = np.full((panel.shape[0] + header, panel.shape[1], 3), 255, dtype=np.uint8)
    canvas[header:] = panel
    cv2.putText(canvas, left_title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        right_title,
        (a.shape[1] + 16, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
    return canvas



AlignmentMethod = Literal["none", "ecc", "phase", "orb", "surf"]
ThresholdMethod = Literal["otsu", "binary", "adaptive"]
KernelShape = Literal["rect", "ellipse", "cross"]
MorphOpName = Literal[
    "open", "close", "dilate", "erode", "tophat", "bottomhat", "hitmiss", "thinning"
]
MorphMethod = Literal["default", "tophat", "bottomhat", "hitmiss", "thinning"]
MORPH_METHODS: tuple[str, ...] = ("default", "tophat", "bottomhat", "hitmiss", "thinning")


@dataclass
class MorphOp:
    """One morphological step applied to the binary difference mask."""

    name: MorphOpName
    kernel_size: int = 3
    shape: KernelShape = "ellipse"
    iterations: int = 1


@dataclass
class MorphConfig:
    """Tunable parameters for the morphological detector."""

    alignment: AlignmentMethod = "ecc"
    ecc_motion: Literal["translation", "euclidean", "affine"] = "translation"
    ecc_max_iters: int = 80
    ecc_eps: float = 1e-5
    orb_features: int = 800
    blur_ksize: int = 3
    threshold_method: ThresholdMethod = "otsu"
    binary_threshold: int = 25
    adaptive_block_size: int = 31
    adaptive_c: int = 5
    morph_ops: Sequence[MorphOp] = field(
        default_factory=lambda: (
            MorphOp("open", kernel_size=3, shape="ellipse"),
            MorphOp("close", kernel_size=5, shape="ellipse"),
            MorphOp("dilate", kernel_size=3, shape="rect"),
        )
    )
    min_area: int = 20
    max_area: int = 8000
    min_aspect_ratio: float = 0.15
    max_aspect_ratio: float = 6.0
    use_connected_components: bool = True
    box_padding: int = 2
    # --- selectable morphological method (default keeps the original behaviour) ---
    morph_method: MorphMethod = "default"
    hat_kernel: int = 15  # structuring element size for tophat / bottomhat
    hitmiss_inner: int = 3  # foreground core of the hit-or-miss element
    hitmiss_outer: int = 9  # total element size (ring around the core must be background)
    method_dilate: int = 5  # merge step after hitmiss / thinning (0 disables)
    valid_erode: int = 3  # px trimmed from the SURF validity mask (warp border / interpolation ring)
    # Tolerant (morphological) differencing: forgives residual mis-registration up to this many
    # pixels, so trace edges do not light up. 0 = plain |template - test|.
    diff_tolerance: int = 2
    min_score: float = 0.25  # drop components whose mean difference (0..1) is weaker than this
    # Drop components whose thickest point (distance transform of the RAW threshold mask) is below
    # this: 1-px lines along trace edges come from residual mis-registration, not real defects.
    min_thickness: float = 1.5


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _kernel(shape: KernelShape, size: int) -> np.ndarray:
    size = max(1, int(size))
    if size % 2 == 0:
        size += 1
    mapping = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    return cv2.getStructuringElement(mapping[shape], (size, size))


def _ecc_warp_mode(motion: str) -> int:
    return {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
    }[motion]


def align_template(
    template: np.ndarray,
    test: np.ndarray,
    config: MorphConfig,
) -> tuple[np.ndarray, bool, str]:
    """Warp template into the test image frame. Returns (aligned, ok, method_used)."""
    if config.alignment in ("none", "surf"):
        # "surf": reference and SURF-aligned test already share one frame, nothing to warp here.
        return template, True, config.alignment

    h, w = test.shape[:2]
    t_gray = np.float32(_to_gray(template))
    q_gray = np.float32(_to_gray(test))

    if config.alignment == "phase":
        try:
            shift, _response = cv2.phaseCorrelate(t_gray, q_gray)
            dx, dy = shift
            matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            aligned = cv2.warpAffine(
                template,
                matrix,
                (w, h),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return aligned, True, "phase"
        except cv2.error:
            return template, False, "phase_failed"

    if config.alignment == "orb":
        t_u8 = _to_gray(template)
        q_u8 = _to_gray(test)
        orb = cv2.ORB_create(nfeatures=config.orb_features)
        kp1, des1 = orb.detectAndCompute(t_u8, None)
        kp2, des2 = orb.detectAndCompute(q_u8, None)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            return template, False, "orb_failed"
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des1, des2)
        matches = sorted(matches, key=lambda m: m.distance)[:80]
        if len(matches) < 8:
            return template, False, "orb_failed"
        src = np.float32([kp1[m.queryIdx].pt for m in matches])
        dst = np.float32([kp2[m.trainIdx].pt for m in matches])
        homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if homography is None or mask is None or int(mask.sum()) < 6:
            return template, False, "orb_failed"
        aligned = cv2.warpPerspective(template, homography, (w, h), flags=cv2.INTER_LINEAR)
        return aligned, True, "orb"

    # ECC (default), with phase-correlation fallback
    try:
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            config.ecc_max_iters,
            config.ecc_eps,
        )
        _cc, warp = cv2.findTransformECC(
            t_gray,
            q_gray,
            warp,
            _ecc_warp_mode(config.ecc_motion),
            criteria,
            None,
            1,
        )
        aligned = cv2.warpAffine(
            template,
            warp,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned, True, "ecc"
    except cv2.error:
        try:
            shift, _response = cv2.phaseCorrelate(t_gray, q_gray)
            dx, dy = shift
            matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            aligned = cv2.warpAffine(
                template,
                matrix,
                (w, h),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return aligned, True, "ecc_fallback_phase"
        except cv2.error:
            return template, False, "ecc_failed"


def _threshold(diff: np.ndarray, config: MorphConfig) -> np.ndarray:
    if config.threshold_method == "binary":
        _t, mask = cv2.threshold(diff, config.binary_threshold, 255, cv2.THRESH_BINARY)
        return mask
    if config.threshold_method == "adaptive":
        block = config.adaptive_block_size
        if block % 2 == 0:
            block += 1
        return cv2.adaptiveThreshold(
            diff,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            max(3, block),
            config.adaptive_c,
        )
    _t, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return mask


_CV_MORPH_OPS = {
    "open": cv2.MORPH_OPEN,
    "close": cv2.MORPH_CLOSE,
    "dilate": cv2.MORPH_DILATE,
    "erode": cv2.MORPH_ERODE,
    "tophat": cv2.MORPH_TOPHAT,
    "bottomhat": cv2.MORPH_BLACKHAT,
}


def _hit_or_miss(mask: np.ndarray, inner: int, outer: int) -> np.ndarray:
    """Hit-or-miss for isolated specks: an `inner` square of foreground fully
    surrounded by background up to `outer`, OR the inverse (a background hole
    inside foreground). Returns a 0/255 seed mask."""
    inner = max(1, int(inner))
    if inner % 2 == 0:
        inner += 1
    outer = max(int(outer), inner + 2)
    if outer % 2 == 0:
        outer += 1
    element = -np.ones((outer, outer), dtype=np.int8)
    o = (outer - inner) // 2
    element[o : o + inner, o : o + inner] = 1
    binary = ((mask > 0).astype(np.uint8)) * 255
    fg = cv2.morphologyEx(binary, cv2.MORPH_HITMISS, element)
    bg = cv2.morphologyEx(cv2.bitwise_not(binary), cv2.MORPH_HITMISS, element)
    return cv2.bitwise_or(fg, bg)


def _zhang_suen(mask: np.ndarray) -> np.ndarray:
    """Vectorised Zhang-Suen thinning (fallback when cv2.ximgproc is unavailable)."""
    img = np.pad((mask > 0).astype(np.uint8), 1)
    inner = img[1:-1, 1:-1]  # view: writes go to img

    def nb(dy: int, dx: int) -> np.ndarray:
        return img[1 + dy : img.shape[0] - 1 + dy, 1 + dx : img.shape[1] - 1 + dx]

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            ring = (nb(-1, 0), nb(-1, 1), nb(0, 1), nb(1, 1), nb(1, 0), nb(1, -1), nb(0, -1), nb(-1, -1))
            p2, _p3, p4, _p5, p6, _p7, p8, _p9 = ring
            b = sum(r.astype(np.int16) for r in ring)
            seq = ring + (p2,)
            a = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.int16) for k in range(8))
            if step == 0:
                c1, c2 = (p2 * p4 * p6) == 0, (p4 * p6 * p8) == 0
            else:
                c1, c2 = (p2 * p4 * p8) == 0, (p2 * p6 * p8) == 0
            remove = (inner == 1) & (b >= 2) & (b <= 6) & (a == 1) & c1 & c2
            if remove.any():
                inner[remove] = 0
                changed = True
    return inner.astype(np.uint8) * 255


def _thin(mask: np.ndarray) -> np.ndarray:
    binary = ((mask > 0).astype(np.uint8)) * 255
    ximgproc = getattr(cv2, "ximgproc", None)
    if ximgproc is not None:
        return ximgproc.thinning(binary)
    return _zhang_suen(binary)


def _apply_op(img: np.ndarray, step: MorphOp, config: MorphConfig) -> np.ndarray:
    """Apply one MorphOp to a gray image or binary mask."""
    if step.name == "thinning":
        return _thin(img)
    if step.name == "hitmiss":
        return _hit_or_miss(img, config.hitmiss_inner, step.kernel_size)
    kernel = _kernel(step.shape, step.kernel_size)
    return cv2.morphologyEx(img, _CV_MORPH_OPS[step.name], kernel, iterations=step.iterations)


def _apply_morph(mask: np.ndarray, config: MorphConfig) -> np.ndarray:
    out = mask
    for step in config.morph_ops:
        out = _apply_op(out, step, config)
    return out


def _apply_method_mask(mask: np.ndarray, config: MorphConfig) -> np.ndarray:
    """Binary-mask stage for the non-default methods (hats act earlier, on gray images)."""
    out = mask
    if config.morph_method == "hitmiss":
        out = _apply_op(out, MorphOp("hitmiss", kernel_size=config.hitmiss_outer), config)
    elif config.morph_method == "thinning":
        out = _apply_op(out, MorphOp("thinning"), config)
    if config.method_dilate and config.method_dilate > 0:
        out = _apply_op(out, MorphOp("dilate", kernel_size=config.method_dilate, shape="ellipse"), config)
    return out


def _aspect_ratio(width: int, height: int) -> float:
    short = max(1, min(width, height))
    long = max(width, height)
    return long / short


def _boxes_from_components(
    mask: np.ndarray,
    diff: np.ndarray,
    config: MorphConfig,
    raw: np.ndarray | None = None,
) -> list[BoundingBox]:
    h, w = mask.shape[:2]
    num, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[BoundingBox] = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area < config.min_area or area > config.max_area:
            continue
        ratio = _aspect_ratio(bw, bh)
        if ratio < config.min_aspect_ratio or ratio > config.max_aspect_ratio:
            continue
        # score = mean difference over the component's own pixels (not the padded box, which
        # is mostly background and made every score tiny)
        own = labels[y : y + bh, x : x + bw] == i
        # Use only pixels that really exceeded the threshold: the open/close/dilate chain adds a
        # weak ring that used to drag the mean down and drop real defects.
        core = own & (raw[y : y + bh, x : x + bw] > 0) if raw is not None else own
        if not core.any():
            core = own
        score = float(diff[y : y + bh, x : x + bw][core].mean() / 255.0)
        if score < config.min_score:
            continue
        if config.min_thickness > 0 and raw is not None:
            dist = cv2.distanceTransform(np.pad(core.astype(np.uint8), 1), cv2.DIST_L2, 3)
            if dist.max() < config.min_thickness:
                continue
        x1 = max(0, x - config.box_padding)
        y1 = max(0, y - config.box_padding)
        x2 = min(w, x + bw + config.box_padding)
        y2 = min(h, y + bh + config.box_padding)
        boxes.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=None, score=score))
    return boxes


def _boxes_from_contours(
    mask: np.ndarray,
    diff: np.ndarray,
    config: MorphConfig,
) -> list[BoundingBox]:
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BoundingBox] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = int(cv2.contourArea(contour))
        if area < config.min_area or area > config.max_area:
            continue
        ratio = _aspect_ratio(bw, bh)
        if ratio < config.min_aspect_ratio or ratio > config.max_aspect_ratio:
            continue
        x1 = max(0, x - config.box_padding)
        y1 = max(0, y - config.box_padding)
        x2 = min(w, x + bw + config.box_padding)
        y2 = min(h, y + bh + config.box_padding)
        region = diff[y1:y2, x1:x2]
        score = float(region.mean() / 255.0) if region.size else 0.0
        boxes.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=None, score=score))
    return boxes


@dataclass
class DetectResult:
    boxes: list[BoundingBox]
    aligned_template: np.ndarray
    diff: np.ndarray
    mask: np.ndarray
    alignment_ok: bool
    alignment_method: str


class MorphologicalDetector:
    def __init__(self, config: MorphConfig | None = None) -> None:
        self.config = config or MorphConfig()

    def detect(
        self,
        template: np.ndarray,
        test: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> DetectResult:
        """`valid_mask` (SURF validity mask, True = real pixel) hides the black border the
        registration warp leaves in the aligned test image."""
        cfg = self.config
        if template.shape[:2] != test.shape[:2]:
            template = cv2.resize(template, (test.shape[1], test.shape[0]), interpolation=cv2.INTER_LINEAR)

        aligned, ok, method = align_template(template, test, cfg)
        t_gray = _to_gray(aligned)
        q_gray = _to_gray(test)
        if valid_mask is not None:
            valid = (np.asarray(valid_mask) > 0).astype(np.uint8)
            if valid.shape != q_gray.shape:
                valid = cv2.resize(valid, (q_gray.shape[1], q_gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            if cfg.valid_erode > 0:
                valid = cv2.erode(valid, _kernel("ellipse", 2 * cfg.valid_erode + 1))
            # Fill the invalid area with the reference so diff (and hat responses) are 0 there.
            q_gray = np.where(valid > 0, q_gray, t_gray).astype(q_gray.dtype)
        if cfg.morph_method in ("tophat", "bottomhat"):
            hat = MorphOp(cfg.morph_method, kernel_size=cfg.hat_kernel, shape="ellipse")
            t_gray = _apply_op(t_gray, hat, cfg)
            q_gray = _apply_op(q_gray, hat, cfg)
        if cfg.diff_tolerance > 0:
            k = _kernel("ellipse", 2 * cfg.diff_tolerance + 1)
            extra = cv2.subtract(q_gray, cv2.dilate(t_gray, k))  # test brighter than ANY nearby template pixel
            missing = cv2.subtract(cv2.erode(t_gray, k), q_gray)  # test darker than ALL nearby template pixels
            diff = cv2.max(extra, missing)
        else:
            diff = cv2.absdiff(t_gray, q_gray)
        if cfg.blur_ksize and cfg.blur_ksize >= 3:
            k = cfg.blur_ksize + (cfg.blur_ksize % 2 == 0)
            diff = cv2.GaussianBlur(diff, (k, k), 0)

        mask = _threshold(diff, cfg)
        raw_mask = mask.copy()
        if cfg.morph_method == "default":
            mask = _apply_morph(mask, cfg)
        else:
            mask = _apply_method_mask(mask, cfg)

        if cfg.use_connected_components:
            boxes = _boxes_from_components(mask, diff, cfg, raw_mask)
        else:
            boxes = _boxes_from_contours(mask, diff, cfg)
        boxes.sort(key=lambda b: b.score, reverse=True)

        return DetectResult(
            boxes=boxes,
            aligned_template=aligned,
            diff=diff,
            mask=mask,
            alignment_ok=ok,
            alignment_method=method,
        )

    def detect_boxes(
        self, template: np.ndarray, test: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> list[BoundingBox]:
        return self.detect(template, test, valid_mask).boxes


# ---------------------------------------------------------------------------
# SURF module outputs (reference + aligned test + validity mask + homography)
# ---------------------------------------------------------------------------


@dataclass
class SurfResult:
    """What the SURF registration notebook exports for one sample."""

    reference_gray: np.ndarray | None  # template in the reference frame (None if not exported)
    aligned_test: np.ndarray  # test image warped into the reference frame (BGR or gray)
    valid_mask: np.ndarray  # bool, True where the warped test image has real pixels
    homography: np.ndarray  # 3x3, ORIGINAL test coords -> reference/aligned coords
    moving_gray: np.ndarray | None = None  # original (unregistered) test image, gray


def _norm_id(value) -> str:
    """PCBData ids are 8 digits; pandas drops leading zeros (00041000 -> 41000), so normalise."""
    text = str(value).strip()
    return text.zfill(8) if text.isdigit() else text


def _surf_folder(surf_dir: str | Path, sample_id: str) -> Path | None:
    """`surf_dir/<sample_id>/` if it exists, else `surf_dir` itself when its
    registration_data.npz belongs to this sample (the notebook's single-sample export)."""
    root = Path(surf_dir)
    sid = _norm_id(sample_id)
    for name in (sid, sid.lstrip("0") or "0", str(sample_id)):
        if (root / name).is_dir():
            return root / name
    npz = root / "registration_data.npz"
    if npz.is_file():
        with np.load(npz) as data:
            if "sample_id" not in data.files or _norm_id(data["sample_id"]) == sid:
                return root
    return None


def list_surf_samples(surf_dir: str | Path) -> list[str]:
    """Sample ids that have SURF outputs in `surf_dir` (single export and/or per-sample folders)."""
    root = Path(surf_dir)
    ids: set[str] = set()
    npz = root / "registration_data.npz"
    if npz.is_file():
        with np.load(npz) as data:
            if "sample_id" in data.files:
                ids.add(_norm_id(data["sample_id"]))
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and ((sub / "registration_data.npz").is_file() or (sub / "aligned_test.png").is_file()):
            ids.add(_norm_id(sub.name))
    return sorted(ids)


def load_manifest(path: str | Path) -> list[dict]:
    """Read trainval_manifest.csv / test_manifest.csv (sample_id, template_path, test_path,
    annotation_path). Windows backslashes are converted so the paths work anywhere."""
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            row = {"sample_id": _norm_id(r["sample_id"])}
            for key in ("template_path", "test_path", "annotation_path"):
                row[key] = str(r.get(key, "")).replace("\\", "/")
            rows.append(row)
    return rows


def load_surf_outputs(surf_dir: str | Path, sample_id: str) -> SurfResult | None:
    """Read SURF outputs for `sample_id`; returns None when none exist for it.

    Uses registration_data.npz when present (reference_gray, aligned_image, valid_mask,
    homography), otherwise aligned_test.png + validity_mask.png + homography.npy.
    """
    folder = _surf_folder(surf_dir, sample_id)
    if folder is None:
        return None
    npz = folder / "registration_data.npz"
    if npz.is_file():
        with np.load(npz) as data:
            ref = np.ascontiguousarray(data["reference_gray"]) if "reference_gray" in data.files else None
            moving = np.ascontiguousarray(data["moving_gray"]) if "moving_gray" in data.files else None
            aligned = data["aligned_image"] if "aligned_image" in data.files else data["aligned_gray"]
            valid = data["valid_mask"] > 0
            homography = np.asarray(data["homography"], dtype=np.float64)
        if aligned.ndim == 3:
            aligned = aligned[..., ::-1]  # notebook stores RGB; OpenCV code here uses BGR
        return SurfResult(ref, np.ascontiguousarray(aligned), valid, homography, moving)

    aligned_path, mask_path, h_path = (
        folder / "aligned_test.png",
        folder / "validity_mask.png",
        folder / "homography.npy",
    )
    if not (aligned_path.is_file() and mask_path.is_file() and h_path.is_file()):
        return None
    aligned = cv2.imread(str(aligned_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if aligned is None or mask is None:
        return None
    return SurfResult(None, aligned, mask > 127, np.asarray(np.load(h_path), dtype=np.float64))


def transform_boxes(
    boxes: Sequence[BoundingBox], matrix: np.ndarray, width: int, height: int
) -> list[BoundingBox]:
    """Map boxes through a 3x3 transform (corners -> axis-aligned hull), clipped to the image.

    homography      : original test frame -> aligned frame (e.g. GT boxes into the aligned frame)
    inv(homography) : aligned frame -> original test frame (detections back onto the GT frame)
    """
    out: list[BoundingBox] = []
    m = np.asarray(matrix, dtype=np.float64)
    for b in boxes:
        corners = np.array([[[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]]], dtype=np.float64)
        pts = cv2.perspectiveTransform(corners, m)[0]
        x1, y1 = np.floor(pts.min(axis=0)).astype(int)
        x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
        moved = replace(b, x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)).clip(width, height)
        if moved.x2 > moved.x1 and moved.y2 > moved.y1:
            out.append(moved)
    return out



# ---------------------------------------------------------------------------
# Topology classifier (no training): polarity + how the defect connects the traces
# ---------------------------------------------------------------------------


def binarize_copper(gray: np.ndarray, copper_dark: bool = True) -> np.ndarray:
    """Whole-image Otsu -> bool copper mask (DeepPCB: copper is dark)."""
    g = _to_gray(gray)
    _t, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (b == 0) if copper_dark else (b > 0)


def _n_components(mask: np.ndarray, connectivity: int) -> int:
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)[0] - 1


def topo_features(t_cu: np.ndarray, q_cu: np.ndarray, box: BoundingBox, margin: int = 8, tol: int = 1) -> dict:
    """Local template-vs-test comparison around `box` (bool copper masks, same frame)."""
    H, W = t_cu.shape
    x1, y1 = max(0, box.x1 - margin), max(0, box.y1 - margin)
    x2, y2 = min(W, box.x2 + margin), min(H, box.y2 + margin)
    t, q = t_cu[y1:y2, x1:x2], q_cu[y1:y2, x1:x2]
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    extra = q & ~cv2.dilate(t.astype(np.uint8), k).astype(bool)  # copper that should not be there
    missing = t & ~cv2.dilate(q.astype(np.uint8), k).astype(bool)  # copper that disappeared
    _n, lab_t = cv2.connectedComponents(t.astype(np.uint8), connectivity=8)
    near = cv2.dilate(extra.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    touched = len(set(np.unique(lab_t[near & t])) - {0})  # template traces the extra copper touches
    return {
        "extra": int(extra.sum()),
        "missing": int(missing.sum()),
        "touched": touched,
        "d_cu": _n_components(q, 8) - _n_components(t, 8),  # copper pieces: +1 split, -1 merge
        "d_bg": _n_components(~q, 4) - _n_components(~t, 4),  # background pieces: +1 new hole
    }


def topo_class(f: dict) -> int:
    if f["extra"] >= f["missing"]:  # extra copper
        if f["touched"] >= 2:
            return 2  # Short: bridges two traces
        return 4 if f["touched"] == 1 else 5  # Spur (hangs off one trace) / Copper (isolated island)
    if f["d_cu"] > 0:
        return 1  # Open: trace split in two
    if f["d_bg"] > 0:
        return 6  # Pin-hole: enclosed hole inside copper
    return 3  # Mousebite: bite on the trace edge


class TopologyClassifier:
    """Same interface as DefectClassifier.predict_boxes, but rule based (nothing to train/save)."""

    def __init__(self, copper_dark: bool = True) -> None:
        self.copper_dark = copper_dark

    def predict_boxes(
        self, template: np.ndarray, test: np.ndarray, boxes: Sequence[BoundingBox]
    ) -> list[BoundingBox]:
        if not boxes:
            return []
        t_cu = binarize_copper(template, self.copper_dark)
        q_cu = binarize_copper(test, self.copper_dark)
        return [replace(b, class_id=topo_class(topo_features(t_cu, q_cu, b))) for b in boxes]

# ---------------------------------------------------------------------------
# Data-driven defect-class prediction (trained from trainval annotations)
# ---------------------------------------------------------------------------

CHANGED_THRESHOLD = 20  # |test - template| above this counts as a changed pixel
FEATURE_NAMES = (
    "log_long", "log_short", "log_aspect", "log_area",
    "mean_abs_diff", "changed_frac", "polarity", "template_mean", "test_std",
)


def box_features(template_gray: np.ndarray, test_gray: np.ndarray, box: BoundingBox) -> np.ndarray:
    h, w = test_gray.shape[:2]
    b = box.clip(w, h)
    tc = template_gray[b.y1 : b.y2, b.x1 : b.x2].astype(np.float32)
    qc = test_gray[b.y1 : b.y2, b.x1 : b.x2].astype(np.float32)
    if tc.size == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    diff = qc - tc
    absd = np.abs(diff)
    changed = absd > CHANGED_THRESHOLD
    polarity = float(diff[changed].mean() if changed.any() else diff.mean()) / 255.0
    bw, bh = max(1, b.x2 - b.x1), max(1, b.y2 - b.y1)
    long_s, short_s = max(bw, bh), min(bw, bh)
    return np.array(
        [
            np.log1p(long_s),
            np.log1p(short_s),
            np.log(long_s / short_s),
            np.log1p(bw * bh),
            float(absd.mean()) / 255.0,
            float(changed.mean()),
            polarity,
            float(tc.mean()) / 255.0,
            float(qc.std()) / 255.0,
        ],
        dtype=np.float64,
    )


class DefectClassifier:
    VAR_FLOOR = 0.05  # in z-scored units; keeps tiny-variance features from dominating

    def __init__(self, classes, mu, sd, means, variances, log_priors) -> None:
        self.classes = [int(c) for c in classes]
        self.mu = np.asarray(mu, dtype=np.float64)
        self.sd = np.asarray(sd, dtype=np.float64)
        self.means = np.asarray(means, dtype=np.float64)
        self.variances = np.asarray(variances, dtype=np.float64)
        self.log_priors = np.asarray(log_priors, dtype=np.float64)

    @classmethod
    def fit(cls, features: np.ndarray, labels: Sequence[int]) -> "DefectClassifier":
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=int)
        if len(x) == 0:
            raise ValueError("No training boxes found; check the dataset path / trainval split.")
        mu = x.mean(axis=0)
        sd = np.maximum(x.std(axis=0), 1e-6)
        z = (x - mu) / sd
        classes = sorted(int(c) for c in np.unique(y))
        means, variances, priors = [], [], []
        for c in classes:
            zc = z[y == c]
            means.append(zc.mean(axis=0))
            variances.append(np.maximum(zc.var(axis=0), cls.VAR_FLOOR))
            priors.append(len(zc) / len(z))
        return cls(classes, mu, sd, means, variances, np.log(priors))

    def predict(self, features: np.ndarray) -> list[int]:
        z = (np.atleast_2d(features) - self.mu) / self.sd
        ll = -0.5 * (
            np.log(2 * np.pi * self.variances)[None, :, :]
            + (z[:, None, :] - self.means[None, :, :]) ** 2 / self.variances[None, :, :]
        ).sum(axis=2)
        return [self.classes[i] for i in np.argmax(ll + self.log_priors[None, :], axis=1)]

    def predict_boxes(
        self, template: np.ndarray, test: np.ndarray, boxes: Sequence[BoundingBox]
    ) -> list[BoundingBox]:
        """Return new boxes with class_id set (BoundingBox is frozen -> dataclasses.replace)."""
        if not boxes:
            return []
        t_gray, q_gray = _to_gray(template), _to_gray(test)
        feats = np.stack([box_features(t_gray, q_gray, b) for b in boxes])
        return [replace(b, class_id=int(c)) for b, c in zip(boxes, self.predict(feats))]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "classes": self.classes,
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "means": self.means.tolist(),
            "variances": self.variances.tolist(),
            "log_priors": self.log_priors.tolist(),
            "features": list(FEATURE_NAMES),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DefectClassifier":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("features") != list(FEATURE_NAMES):
            raise ValueError("Saved classifier uses a different feature set; retrain it.")
        return cls(d["classes"], d["mu"], d["sd"], d["means"], d["variances"], d["log_priors"])


def train_classifier(rows: Sequence[dict], surf_dir: str | Path | None = None) -> DefectClassifier:
    """Fit from GT boxes listed in a trainval manifest (see load_manifest).

    Samples that have SURF outputs in `surf_dir` are used in the aligned frame (GT boxes are
    mapped with the homography) so training matches the frame used at prediction time;
    the others fall back to the raw template/test pair from the manifest.
    """
    feats: list[np.ndarray] = []
    labels: list[int] = []
    n_surf = 0
    for row in rows:
        ann = Path(row["annotation_path"])
        if not ann.is_file():
            continue
        boxes = parse_annotations(ann)
        surf = load_surf_outputs(surf_dir, row["sample_id"]) if surf_dir else None
        if surf is not None:
            n_surf += 1
            t_gray = surf.reference_gray
            if t_gray is None:
                if not Path(row["template_path"]).is_file():
                    continue
                t_gray = read_image(row["template_path"], grayscale=True)
            q_gray = _to_gray(surf.aligned_test)
            boxes = transform_boxes(boxes, surf.homography, q_gray.shape[1], q_gray.shape[0])
        else:
            if not (Path(row["template_path"]).is_file() and Path(row["test_path"]).is_file()):
                continue
            t_gray = read_image(row["template_path"], grayscale=True)
            q_gray = read_image(row["test_path"], grayscale=True)
        if t_gray.shape != q_gray.shape:
            t_gray = cv2.resize(t_gray, (q_gray.shape[1], q_gray.shape[0]))
        for box in boxes:
            if box.class_id in VALID_CLASS_IDS and box.is_valid():
                feats.append(box_features(t_gray, q_gray, box))
                labels.append(int(box.class_id))
    if surf_dir:
        print(f"Classifier: {n_surf}/{len(rows)} training samples used SURF-aligned pairs")
    return DefectClassifier.fit(np.stack(feats) if feats else np.empty((0, len(FEATURE_NAMES))), labels)