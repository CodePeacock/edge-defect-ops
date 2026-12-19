"""Ground-truth loading, IoU matching, and comparison canvas rendering (headless-safe)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


@dataclass
class BoxRecord:
    class_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float = 1.0


@dataclass
class FrameEvaluation:
    tp_preds: list[tuple[BoxRecord, float]]
    fp_preds: list[tuple[BoxRecord, float]]
    matched_gt_indices: set[int]
    fn_gts: list[BoxRecord]
    precision: float
    recall: float
    mean_iou: float

    @property
    def has_error(self) -> bool:
        return bool(self.fp_preds or self.fn_gts)


def resolve_label_path(image_path: Path, labels_dir: Path | None = None) -> Path:
    """Resolve YOLO label .txt path from an image path or explicit labels directory."""
    if labels_dir is not None:
        return labels_dir / f"{image_path.stem}.txt"

    parts = list(image_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")

    return image_path.with_suffix(".txt")


def load_yolo_ground_truth(
    label_path: Path,
    img_w: int,
    img_h: int,
    class_names: list[str] | None = None,
) -> list[BoxRecord]:
    """Load YOLO normalized labels into absolute xyxy BoxRecord entries."""
    names = class_names or DEFAULT_CLASS_NAMES
    if not label_path.exists():
        return []

    boxes: list[BoxRecord] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (xc - bw / 2.0) * img_w)
        y1 = max(0.0, (yc - bh / 2.0) * img_h)
        x2 = min(float(img_w), (xc + bw / 2.0) * img_w)
        y2 = min(float(img_h), (yc + bh / 2.0) * img_h)
        cls_name = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
        boxes.append(BoxRecord(cls_id, cls_name, (x1, y1, x2, y2), confidence=1.0))
    return boxes


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two xyxy bounding boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def match_predictions(
    gt_boxes: list[BoxRecord],
    pred_boxes: list[BoxRecord],
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.25,
) -> FrameEvaluation:
    """Greedily match predictions to same-class GT boxes and record real overlap IoU for FPs."""
    filtered_preds = sorted(
        [p for p in pred_boxes if p.confidence >= conf_threshold],
        key=lambda p: p.confidence,
        reverse=True,
    )

    matched_gt: set[int] = set()
    tp_preds: list[tuple[BoxRecord, float]] = []
    fp_preds: list[tuple[BoxRecord, float]] = []

    for pred in filtered_preds:
        best_unmatched_iou = 0.0
        best_gt_idx = -1
        best_any_same_cls_iou = 0.0

        for gt_idx, gt in enumerate(gt_boxes):
            if gt.class_id != pred.class_id:
                continue
            iou = compute_iou(pred.bbox_xyxy, gt.bbox_xyxy)
            if iou > best_any_same_cls_iou:
                best_any_same_cls_iou = iou
            if gt_idx not in matched_gt and iou > best_unmatched_iou:
                best_unmatched_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0 and best_unmatched_iou >= iou_threshold:
            matched_gt.add(best_gt_idx)
            tp_preds.append((pred, round(best_unmatched_iou, 3)))
        else:
            fp_preds.append((pred, round(best_any_same_cls_iou, 3)))

    fn_gts = [gt for idx, gt in enumerate(gt_boxes) if idx not in matched_gt]
    tp_n = len(tp_preds)
    fp_n = len(fp_preds)
    fn_n = len(fn_gts)

    precision = tp_n / (tp_n + fp_n) if (tp_n + fp_n) > 0 else (1.0 if fn_n == 0 else 0.0)
    recall = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else (1.0 if fp_n == 0 else 0.0)
    mean_iou = float(np.mean([iou for _, iou in tp_preds])) if tp_preds else 0.0

    return FrameEvaluation(
        tp_preds=tp_preds,
        fp_preds=fp_preds,
        matched_gt_indices=matched_gt,
        fn_gts=fn_gts,
        precision=round(precision, 4),
        recall=round(recall, 4),
        mean_iou=round(mean_iou, 4),
    )


def load_predictions_jsonl(results_path: Path) -> list[dict[str, Any]]:
    """Load saved post-inference prediction records from a JSONL file."""
    if not results_path.exists():
        raise FileNotFoundError(f"Prediction results file not found: {results_path}")

    records: list[dict[str, Any]] = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"Prediction results file is empty: {results_path}")
    return records


def _draw_labeled_box(
    canvas: np.ndarray,
    box: tuple[float, float, float, float],
    label: str,
    color_bgr: tuple[int, int, int],
    scale: float,
    dashed: bool = False,
) -> None:
    x1 = int(round(box[0] * scale))
    y1 = int(round(box[1] * scale))
    x2 = int(round(box[2] * scale))
    y2 = int(round(box[3] * scale))

    if dashed:
        step = 10
        for x in range(x1, x2, step * 2):
            cv2.line(canvas, (x, y1), (min(x + step, x2), y1), color_bgr, 2)
            cv2.line(canvas, (x, y2), (min(x + step, x2), y2), color_bgr, 2)
        for y in range(y1, y2, step * 2):
            cv2.line(canvas, (x1, y), (x1, min(y + step, y2)), color_bgr, 2)
            cv2.line(canvas, (x2, y), (x2, min(y + step, y2)), color_bgr, 2)
    else:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, 2)

    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    ty = max(th + 6, y1 - 4)
    cv2.rectangle(
        canvas,
        (x1, ty - th - 4),
        (min(canvas.shape[1] - 1, x1 + tw + 6), ty + baseline),
        color_bgr,
        -1,
    )
    cv2.putText(
        canvas,
        label,
        (x1 + 3, ty - 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _add_header(panel: np.ndarray, title: str, bg_bgr: tuple[int, int, int]) -> np.ndarray:
    header_h = 34
    header = np.full((header_h, panel.shape[1], 3), bg_bgr, dtype=np.uint8)
    cv2.putText(
        header,
        title,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, panel])


def render_comparison_canvas(
    image_bgr: np.ndarray,
    gt_boxes: list[BoxRecord],
    eval_result: FrameEvaluation,
    mode: str = "side_by_side",
    target_pane_size: int = 500,
    backend_label: str = "",
    inference_ms: float = 0.0,
) -> np.ndarray:
    """Render side-by-side or overlay Ground Truth vs. Prediction visual canvas (BGR)."""
    h, w = image_bgr.shape[:2]
    scale = target_pane_size / max(h, w)
    resized = cv2.resize(
        image_bgr,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_CUBIC,
    )

    green = (34, 150, 34)  # TP / Matched GT
    amber = (0, 145, 235)  # FN (Missed Ground Truth)
    red = (36, 36, 220)  # FP (False Positive)

    if mode == "overlay":
        overlay = resized.copy()
        for idx, gt in enumerate(gt_boxes):
            is_hit = idx in eval_result.matched_gt_indices
            tag = f"GT:{gt.class_name}" if is_hit else f"FN:{gt.class_name}"
            _draw_labeled_box(
                overlay, gt.bbox_xyxy, tag, green if is_hit else amber, scale, dashed=True
            )
        for pred, iou in eval_result.tp_preds:
            tag = f"TP:{pred.class_name} {pred.confidence:.2f} (IoU {iou:.2f})"
            _draw_labeled_box(overlay, pred.bbox_xyxy, tag, green, scale)
        for pred, iou in eval_result.fp_preds:
            iou_note = f" (IoU {iou:.2f})" if iou > 0.0 else ""
            tag = f"FP:{pred.class_name} {pred.confidence:.2f}{iou_note}"
            _draw_labeled_box(overlay, pred.bbox_xyxy, tag, red, scale)
        title = (
            f"Overlay (Dashed=GT, Solid=Pred) | {backend_label} {inference_ms:.2f} ms | "
            f"TP={len(eval_result.tp_preds)} FP={len(eval_result.fp_preds)} "
            f"FN={len(eval_result.fn_gts)}"
        )
        return _add_header(overlay, title, (30, 41, 59))

    gt_pane = resized.copy()
    for idx, gt in enumerate(gt_boxes):
        is_hit = idx in eval_result.matched_gt_indices
        tag = f"{gt.class_name} [HIT]" if is_hit else f"{gt.class_name} [MISSED]"
        _draw_labeled_box(gt_pane, gt.bbox_xyxy, tag, green if is_hit else amber, scale)

    pred_pane = resized.copy()
    for pred, iou in eval_result.tp_preds:
        tag = f"{pred.class_name} {pred.confidence:.2f} (IoU {iou:.2f})"
        _draw_labeled_box(pred_pane, pred.bbox_xyxy, tag, green, scale)
    for pred, iou in eval_result.fp_preds:
        iou_note = f" (IoU {iou:.2f})" if iou > 0.0 else ""
        tag = f"FP: {pred.class_name} {pred.confidence:.2f}{iou_note}"
        _draw_labeled_box(pred_pane, pred.bbox_xyxy, tag, red, scale)

    gt_panel = _add_header(
        gt_pane,
        f"Ground Truth ({len(gt_boxes)} boxes | Missed FN={len(eval_result.fn_gts)})",
        (15, 76, 58),
    )
    pred_panel = _add_header(
        pred_pane,
        f"Prediction [{backend_label} {inference_ms:.2f} ms] "
        f"(TP={len(eval_result.tp_preds)} | FP={len(eval_result.fp_preds)})",
        (30, 58, 138),
    )
    divider = np.full((gt_panel.shape[0], 6, 3), (226, 232, 240), dtype=np.uint8)
    return np.hstack([gt_panel, divider, pred_panel])
