"""High-speed async camera stream simulator with tabulated smart logging."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from src.utils.smart_logger import append_table_section
from src.visualization.evaluator import (
    DEFAULT_CLASS_NAMES,
    BoxRecord,
    load_yolo_ground_truth,
    match_predictions,
    resolve_label_path,
)


def _log_post_inference_gt_summary(
    records: list[dict[str, Any]],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> None:
    """Compute and log tabulated Overall + Per-Class TP/FP/FN/P/R/F1 vs YOLO ground truth."""
    per_cls: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    all_ious: list[float] = []
    error_frames: list[dict[str, Any]] = []
    evaluated_imgs = 0

    for rec in records:
        img_path = Path(rec["image_path"])
        lbl_path = resolve_label_path(img_path)
        if not img_path.exists() or not lbl_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_yolo_ground_truth(lbl_path, w, h)
        preds = [
            BoxRecord(
                class_id=int(d["class_id"]),
                class_name=str(d["class_name"]),
                bbox_xyxy=tuple(map(float, d["bbox_xyxy"])),  # type: ignore[arg-type]
                confidence=float(d["confidence"]),
            )
            for d in rec.get("detections", [])
        ]
        ev = match_predictions(gt, preds, iou_threshold=iou_thresh, conf_threshold=conf_thresh)
        evaluated_imgs += 1

        for box, iou in ev.tp_preds:
            per_cls[box.class_name]["tp"] += 1
            all_ious.append(iou)
        for box, _iou in ev.fp_preds:
            per_cls[box.class_name]["fp"] += 1
        for box in ev.fn_gts:
            per_cls[box.class_name]["fn"] += 1

        if ev.has_error:
            error_frames.append(
                {
                    "Image": rec["filename"],
                    "TP": len(ev.tp_preds),
                    "FP": len(ev.fp_preds),
                    "FN": len(ev.fn_gts),
                    "Precision": ev.precision,
                    "Recall": ev.recall,
                    "Inf (ms)": rec.get("inference_ms", 0.0),
                }
            )

    if evaluated_imgs == 0:
        return

    rows: list[dict[str, Any]] = []
    tot_tp = tot_fp = tot_fn = 0
    for cls_name in DEFAULT_CLASS_NAMES:
        tp = per_cls[cls_name]["tp"]
        fp = per_cls[cls_name]["fp"]
        fn = per_cls[cls_name]["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec_s = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec_s / (prec + rec_s) if (prec + rec_s) else 0.0
        rows.append(
            {
                "Class": cls_name,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Precision": round(prec, 4),
                "Recall": round(rec_s, 4),
                "F1": round(f1, 4),
            }
        )

    tot_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    tot_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    tot_f1 = 2 * tot_p * tot_r / (tot_p + tot_r) if (tot_p + tot_r) else 0.0
    mean_iou = float(np.mean(all_ious)) if all_ious else 0.0
    rows.append(
        {
            "Class": "ALL (Overall)",
            "TP": tot_tp,
            "FP": tot_fp,
            "FN": tot_fn,
            "Precision": round(tot_p, 4),
            "Recall": round(tot_r, 4),
            "F1": round(tot_f1, 4),
        }
    )

    append_table_section(
        "Phase 6: Post-Inference vs. Ground Truth Audit",
        rows,
        subtitle=(
            f"Evaluated {evaluated_imgs} unique images at conf>={conf_thresh:.2f}, "
            f"IoU>={iou_thresh:.2f} | Mean TP IoU={mean_iou:.4f} | "
            f"Images with errors={len(error_frames)}/{evaluated_imgs}"
        ),
        csv_name="inference_gt_audit.csv",
    )

    top_errors = sorted(error_frames, key=lambda r: r["FP"] + r["FN"], reverse=True)[:10]
    if top_errors:
        append_table_section(
            "Phase 6b: Top 10 Highest-Error Images (Inspect First in GUI)",
            top_errors,
            subtitle="Sorted by total (FP + FN) count for rapid visual triage.",
            csv_name="top_error_images.csv",
        )


async def run_load_test(
    url: str,
    image_dir: Path,
    total_requests: int,
    concurrency: int,
    batch_size: int,
    save_results: Path | None = None,
    max_images: int = 100,
) -> None:
    img_paths = sorted(
        p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".png", ".bmp"}
    )
    if not img_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    selected_paths = img_paths[:max_images] if max_images > 0 else img_paths
    payloads = [(p, p.name, p.read_bytes()) for p in selected_paths]
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    saved_records: list[dict[str, Any]] = []
    total_bytes = 0
    failed = 0

    endpoint = (
        f"{url.rstrip('/')}/predict/batch" if batch_size > 1 else f"{url.rstrip('/')}/predict"
    )

    async def send_one(client: httpx.AsyncClient, idx: int) -> None:
        nonlocal total_bytes, failed
        async with sem:
            t0 = time.perf_counter()
            try:
                if batch_size == 1:
                    path, name, data = payloads[idx % len(payloads)]
                    total_bytes += len(data)
                    resp = await client.post(endpoint, files={"file": (name, data, "image/jpeg")})
                    resp.raise_for_status()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    if save_results is not None:
                        body = resp.json()
                        saved_records.append(
                            {
                                "image_path": str(path.resolve()),
                                "filename": name,
                                "frame_id": body.get("frame_id", ""),
                                "backend": body.get("backend", ""),
                                "inference_ms": body.get("inference_ms", 0.0),
                                "detections": body.get("detections", []),
                            }
                        )
                else:
                    batch_items = [
                        payloads[(idx * batch_size + k) % len(payloads)] for k in range(batch_size)
                    ]
                    files = []
                    for _, name, data in batch_items:
                        total_bytes += len(data)
                        files.append(("files", (name, data, "image/jpeg")))
                    resp = await client.post(endpoint, files=files)
                    resp.raise_for_status()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    if save_results is not None:
                        body = resp.json()
                        for (path, name, _), item in zip(batch_items, body.get("results", [])):
                            saved_records.append(
                                {
                                    "image_path": str(path.resolve()),
                                    "filename": name,
                                    "frame_id": item.get("frame_id", ""),
                                    "backend": item.get("backend", body.get("backend", "")),
                                    "inference_ms": item.get("inference_ms", 0.0),
                                    "detections": item.get("detections", []),
                                }
                            )
            except Exception:
                failed += 1

    t_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=30.0) as client:
        await asyncio.gather(*(send_one(client, i) for i in range(total_requests)))
    elapsed = time.perf_counter() - t_start

    total_frames = (total_requests - failed) * batch_size
    arr = np.array(latencies_ms) if latencies_ms else np.array([0.0])
    fps = total_frames / max(elapsed, 1e-6)
    mb_s = (total_bytes / (1024**2)) / max(elapsed, 1e-6)

    print("\n=== Stream Simulator Report ===")
    print(f"Endpoint:         {endpoint}")
    print(f"Frames Processed: {total_frames} (Failed requests: {failed})")
    print(f"Elapsed Time:     {elapsed:.2f} s")
    print(f"Throughput:       {fps:.1f} FPS | {mb_s:.2f} MB/s")
    print(
        f"End-to-End Lat:   mean={np.mean(arr):.2f} ms | p95={np.percentile(arr, 95):.2f} ms | "
        f"p99={np.percentile(arr, 99):.2f} ms"
    )

    append_table_section(
        f"Phase 5: Live API Inference Load Test (batch={batch_size}, conc={concurrency})",
        [
            {
                "Endpoint": endpoint,
                "Batch": batch_size,
                "Concurrency": concurrency,
                "Frames": total_frames,
                "Failed": failed,
                "Elapsed (s)": round(elapsed, 2),
                "FPS": round(fps, 1),
                "MB/s": round(mb_s, 2),
                "Mean (ms)": round(float(np.mean(arr)), 2),
                "P95 (ms)": round(float(np.percentile(arr, 95)), 2),
                "P99 (ms)": round(float(np.percentile(arr, 99)), 2),
            }
        ],
        csv_name=f"api_load_b{batch_size}.csv",
    )

    # Persist predictions AFTER load test so disk I/O never skews throughput
    if save_results is not None and saved_records:
        unique_by_path: dict[str, dict[str, Any]] = {}
        for rec in saved_records:
            unique_by_path[rec["image_path"]] = rec
        sorted_recs = sorted(unique_by_path.values(), key=lambda r: r["filename"])
        save_results.parent.mkdir(parents=True, exist_ok=True)
        with save_results.open("w", encoding="utf-8") as fh:
            for rec in sorted_recs:
                fh.write(json.dumps(rec) + "\n")
        print(f"Saved {len(sorted_recs)} unique image predictions -> {save_results}")
        _log_post_inference_gt_summary(sorted_recs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument(
        "--image-dir", type=Path, default=Path("data/processed/neu_det/images/test")
    )
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=100, help="0 = load all images.")
    parser.add_argument(
        "--save-results",
        type=Path,
        default=None,
        help="Optional JSONL path to save post-inference detections for GUI comparison.",
    )
    args = parser.parse_args()

    asyncio.run(
        run_load_test(
            args.url,
            args.image_dir,
            args.requests,
            args.concurrency,
            args.batch_size,
            args.save_results,
            args.max_images,
        )
    )
