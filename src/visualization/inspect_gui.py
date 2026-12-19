"""Post-inference desktop GUI for visual Ground Truth vs. Prediction inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2

from src.visualization.evaluator import (
    DEFAULT_CLASS_NAMES,
    BoxRecord,
    FrameEvaluation,
    load_predictions_jsonl,
    load_yolo_ground_truth,
    match_predictions,
    render_comparison_canvas,
    resolve_label_path,
)


def _to_pred_boxes(raw_dets: list[dict[str, Any]]) -> list[BoxRecord]:
    boxes: list[BoxRecord] = []
    for d in raw_dets:
        x1, y1, x2, y2 = map(float, d["bbox_xyxy"])
        boxes.append(
            BoxRecord(
                class_id=int(d["class_id"]),
                class_name=str(d["class_name"]),
                bbox_xyxy=(x1, y1, x2, y2),
                confidence=float(d["confidence"]),
            )
        )
    return boxes


def generate_offline_predictions(
    model_path: Path,
    backend: str,
    image_dir: Path,
    out_jsonl: Path,
    imgsz: int = 640,
    conf: float = 0.05,
    device: str = "0",
) -> Path:
    """Run local post-hoc batch inference first and save JSONL before opening the GUI."""
    from src.inference.engines import create_engine

    img_paths = sorted(
        p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".png", ".bmp"}
    )
    if not img_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    engine = create_engine(backend, str(model_path), imgsz=imgsz, conf=conf, device=device)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            dets, inf_ms = engine.predict(img)
            rec = {
                "image_path": str(img_path.resolve()),
                "filename": img_path.name,
                "frame_id": img_path.stem,
                "backend": engine.backend_name,
                "inference_ms": inf_ms,
                "detections": dets,
            }
            fh.write(json.dumps(rec) + "\n")
    print(f"Completed offline inference on {len(img_paths)} images -> {out_jsonl}")
    return out_jsonl


def export_headless_comparisons(
    records: list[dict[str, Any]],
    export_dir: Path,
    labels_dir: Path | None,
    conf_thresh: float,
    iou_thresh: float,
    mode: str,
) -> None:
    """Save comparison PNGs headlessly without opening a desktop window."""
    export_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        img_path = Path(rec["image_path"])
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_yolo_ground_truth(resolve_label_path(img_path, labels_dir), w, h)
        preds = _to_pred_boxes(rec.get("detections", []))
        ev = match_predictions(gt, preds, iou_threshold=iou_thresh, conf_threshold=conf_thresh)
        canvas = render_comparison_canvas(
            img,
            gt,
            ev,
            mode=mode,
            backend_label=rec.get("backend", ""),
            inference_ms=float(rec.get("inference_ms", 0.0)),
        )
        cv2.imwrite(str(export_dir / f"cmp_{img_path.stem}.png"), canvas)
    print(f"Exported comparison images -> {export_dir}")


def launch_gui(
    records: list[dict[str, Any]],
    labels_dir: Path | None = None,
    snapshot_dir: Path = Path("results/snapshots"),
) -> None:
    """Launch interactive light-theme Tkinter GUI comparing Ground Truth vs. Predictions."""
    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
    except ImportError as exc:
        raise RuntimeError(
            "Tkinter is required for the desktop GUI. On Ubuntu/WSL2 run: "
            "sudo apt-get update && sudo apt-get install -y python3-tk"
        ) from exc

    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("EdgeDefect-Ops | Post-Inference Ground Truth vs. Prediction Inspector")
    root.configure(bg="#F8FAFC")
    root.geometry("1160x820")

    style = ttk.Style()
    style.theme_use("clam")

    conf_var = tk.DoubleVar(value=0.25)
    iou_var = tk.DoubleVar(value=0.50)
    mode_var = tk.StringVar(value="side_by_side")
    filter_var = tk.StringVar(value="All Images")

    filtered_indices: list[int] = list(range(len(records)))
    cursor: dict[str, Any] = {"pos": 0, "photo": None, "last_canvas": None, "last_name": ""}
    cache: dict[int, tuple[Any, list[BoxRecord], list[BoxRecord]]] = {}

    def get_item(rec_idx: int) -> tuple[Any, list[BoxRecord], list[BoxRecord]]:
        if rec_idx not in cache:
            rec = records[rec_idx]
            img_path = Path(rec["image_path"])
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Image not found on disk: {img_path}")
            h, w = img.shape[:2]
            gt = load_yolo_ground_truth(resolve_label_path(img_path, labels_dir), w, h)
            preds = _to_pred_boxes(rec.get("detections", []))
            cache[rec_idx] = (img, gt, preds)
        return cache[rec_idx]

    summary_lbl = tk.Label(
        root,
        text="Loading...",
        bg="#0F172A",
        fg="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        anchor="w",
        padx=14,
        pady=8,
    )
    summary_lbl.pack(fill="x")

    ctrl = tk.Frame(root, bg="#FFFFFF", bd=1, relief="solid", padx=10, pady=8)
    ctrl.pack(fill="x", padx=12, pady=(10, 6))

    nav_lbl = tk.Label(
        ctrl, text="0 / 0", bg="#FFFFFF", fg="#0F172A", font=("Segoe UI", 10, "bold")
    )

    def recompute_filter(*_args: Any) -> None:
        nonlocal filtered_indices
        c_th = conf_var.get()
        i_th = iou_var.get()
        flt = filter_var.get()

        total_tp = total_fp = total_fn = 0
        matched_indices: list[int] = []
        for idx, _rec in enumerate(records):
            _, gt, preds = get_item(idx)
            ev = match_predictions(gt, preds, iou_threshold=i_th, conf_threshold=c_th)
            total_tp += len(ev.tp_preds)
            total_fp += len(ev.fp_preds)
            total_fn += len(ev.fn_gts)

            keep = True
            if flt == "Errors Only (FP or FN)":
                keep = ev.has_error
            elif flt == "Missed Defects (FN)":
                keep = bool(ev.fn_gts)
            elif flt == "False Alarms (FP)":
                keep = bool(ev.fp_preds)
            elif flt == "Perfect Matches":
                keep = not ev.has_error
            elif flt in DEFAULT_CLASS_NAMES:
                keep = any(b.class_name == flt for b in gt) or any(
                    b.class_name == flt and b.confidence >= c_th for b in preds
                )
            if keep:
                matched_indices.append(idx)

        prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
        rec_score = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
        f1 = 2 * prec * rec_score / (prec + rec_score) if (prec + rec_score) else 0.0
        avg_ms = sum(float(r.get("inference_ms", 0.0)) for r in records) / max(len(records), 1)
        summary_lbl.config(
            text=(
                f"Dataset ({len(records)} imgs)  |  TP: {total_tp}   FP: {total_fp}   "
                f"FN: {total_fn}  |  Precision: {prec:.3f}   Recall: {rec_score:.3f}   "
                f"F1: {f1:.3f}  |  Avg Inference: {avg_ms:.2f} ms"
            )
        )
        filtered_indices = matched_indices
        cursor["pos"] = 0
        render_current()

    img_label = tk.Label(root, bg="#F8FAFC")
    img_label.pack(pady=6, expand=True)

    cols = ("Source", "Class", "Confidence", "IoU", "Status", "BBox (x1, y1, x2, y2)")
    tree = ttk.Treeview(root, columns=cols, show="headings", height=6)
    for col, width in zip(cols, [110, 140, 100, 80, 130, 260]):
        tree.heading(col, text=col)
        tree.column(col, width=width, anchor="center")
    tree.pack(fill="x", padx=12, pady=(0, 10))

    def populate_table(ev: FrameEvaluation) -> None:
        for row in tree.get_children():
            tree.delete(row)
        for pred, iou in ev.tp_preds:
            tree.insert(
                "",
                "end",
                values=(
                    "Prediction",
                    pred.class_name,
                    f"{pred.confidence:.3f}",
                    f"{iou:.3f}",
                    "TP (Match)",
                    str(tuple(round(v, 1) for v in pred.bbox_xyxy)),
                ),
            )
        for pred, iou in ev.fp_preds:
            status = "FP (Loc Shift)" if iou > 0.0 else "FP (False Alarm)"
            tree.insert(
                "",
                "end",
                values=(
                    "Prediction",
                    pred.class_name,
                    f"{pred.confidence:.3f}",
                    f"{iou:.3f}",
                    status,
                    str(tuple(round(v, 1) for v in pred.bbox_xyxy)),
                ),
            )
        for gt_box in ev.fn_gts:
            tree.insert(
                "",
                "end",
                values=(
                    "Ground Truth",
                    gt_box.class_name,
                    "1.000",
                    "0.000",
                    "FN (Missed)",
                    str(tuple(round(v, 1) for v in gt_box.bbox_xyxy)),
                ),
            )

    def render_current(*_args: Any) -> None:
        if not filtered_indices:
            nav_lbl.config(text="0 / 0 (No matches)")
            img_label.config(image="", text="No images match the current filter.")
            for row in tree.get_children():
                tree.delete(row)
            return

        pos = max(0, min(cursor["pos"], len(filtered_indices) - 1))
        cursor["pos"] = pos
        rec_idx = filtered_indices[pos]
        rec = records[rec_idx]
        img, gt, preds = get_item(rec_idx)

        ev = match_predictions(
            gt, preds, iou_threshold=iou_var.get(), conf_threshold=conf_var.get()
        )
        canvas_bgr = render_comparison_canvas(
            img,
            gt,
            ev,
            mode=mode_var.get(),
            target_pane_size=500,
            backend_label=str(rec.get("backend", "")),
            inference_ms=float(rec.get("inference_ms", 0.0)),
        )
        cursor["last_canvas"] = canvas_bgr
        cursor["last_name"] = Path(rec["filename"]).stem

        canvas_rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(canvas_rgb))
        cursor["photo"] = photo
        img_label.config(image=photo, text="")
        nav_lbl.config(
            text=(
                f"{pos + 1} / {len(filtered_indices)}  |  {rec['filename']}  "
                f"(P={ev.precision:.2f}, R={ev.recall:.2f}, mIoU={ev.mean_iou:.2f})"
            )
        )
        populate_table(ev)

    def step(delta: int) -> None:
        if not filtered_indices:
            return
        cursor["pos"] = (cursor["pos"] + delta) % len(filtered_indices)
        render_current()

    def toggle_mode() -> None:
        mode_var.set("overlay" if mode_var.get() == "side_by_side" else "side_by_side")
        render_current()

    def save_snapshot() -> None:
        if cursor["last_canvas"] is None:
            return
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        out = snapshot_dir / f"{cursor['last_name']}_{mode_var.get()}.png"
        cv2.imwrite(str(out), cursor["last_canvas"])
        messagebox.showinfo("Snapshot Saved", f"Saved comparison image to:\n{out}")

    tk.Button(ctrl, text="◀ Prev", command=lambda: step(-1), width=8).pack(side="left", padx=3)
    tk.Button(ctrl, text="Next ▶", command=lambda: step(1), width=8).pack(side="left", padx=3)
    nav_lbl.pack(side="left", padx=10)

    filter_choices = [
        "All Images",
        "Errors Only (FP or FN)",
        "Missed Defects (FN)",
        "False Alarms (FP)",
        "Perfect Matches",
        *DEFAULT_CLASS_NAMES,
    ]
    filter_cb = ttk.Combobox(
        ctrl, textvariable=filter_var, values=filter_choices, state="readonly", width=21
    )
    filter_cb.pack(side="left", padx=6)
    filter_cb.bind("<<ComboboxSelected>>", recompute_filter)

    tk.Button(ctrl, text="Overlay / Side-by-Side (O)", command=toggle_mode).pack(
        side="left", padx=6
    )
    tk.Button(ctrl, text="Save PNG (S)", command=save_snapshot).pack(side="right", padx=4)

    sliders = tk.Frame(root, bg="#FFFFFF", bd=1, relief="solid", padx=10, pady=4)
    sliders.pack(fill="x", padx=12)

    tk.Label(sliders, text="Conf Threshold:", bg="#FFFFFF").pack(side="left", padx=(4, 2))
    tk.Scale(
        sliders,
        variable=conf_var,
        from_=0.05,
        to=0.95,
        resolution=0.05,
        orient="horizontal",
        length=180,
        bg="#FFFFFF",
        highlightthickness=0,
        command=recompute_filter,
    ).pack(side="left", padx=(0, 18))

    tk.Label(sliders, text="IoU Threshold:", bg="#FFFFFF").pack(side="left", padx=(4, 2))
    tk.Scale(
        sliders,
        variable=iou_var,
        from_=0.10,
        to=0.90,
        resolution=0.05,
        orient="horizontal",
        length=180,
        bg="#FFFFFF",
        highlightthickness=0,
        command=recompute_filter,
    ).pack(side="left")

    legend_txt = "Legend:  Green = TP / Matched GT   |   Amber = FN (Missed)   |   Red = FP"
    tk.Label(sliders, text=legend_txt, bg="#FFFFFF", fg="#475569", font=("Segoe UI", 9)).pack(
        side="right", padx=8
    )

    root.bind("<Left>", lambda _e: step(-1))
    root.bind("<Right>", lambda _e: step(1))
    root.bind("<a>", lambda _e: step(-1))
    root.bind("<d>", lambda _e: step(1))
    root.bind("<o>", lambda _e: toggle_mode())
    root.bind("<s>", lambda _e: save_snapshot())
    root.bind("<Escape>", lambda _e: root.destroy())

    recompute_filter()
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Post-inference GUI to compare model predictions against YOLO ground truth."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/inference_results.jsonl"),
        help="Path to JSONL file saved by stream_simulator.py or --run-offline.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help="Optional explicit YOLO labels folder (auto-resolved if omitted).",
    )
    parser.add_argument(
        "--run-offline",
        action="store_true",
        help="Run local model inference first (saved to --results), then open the GUI.",
    )
    parser.add_argument("--model-path", type=Path, default=Path("models/best_fp16_b1.engine"))
    parser.add_argument("--backend", type=str, default="tensorrt")
    parser.add_argument(
        "--image-dir", type=Path, default=Path("data/processed/neu_det/images/test")
    )
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Headless mode: save comparison PNGs to this folder instead of opening a window.",
    )
    parser.add_argument("--mode", choices=["side_by_side", "overlay"], default="side_by_side")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()

    if args.run_offline:
        generate_offline_predictions(
            model_path=args.model_path,
            backend=args.backend,
            image_dir=args.image_dir,
            out_jsonl=args.results,
            device=args.device,
        )

    records = load_predictions_jsonl(args.results)
    if args.export_dir is not None:
        export_headless_comparisons(
            records, args.export_dir, args.labels_dir, args.conf, args.iou, args.mode
        )
    else:
        launch_gui(records, labels_dir=args.labels_dir)


if __name__ == "__main__":
    main()
