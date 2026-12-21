"""Train YOLOv11 models on NEU-DET with MLflow tracking and tabulated smart logs."""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path
from typing import Any

import mlflow
from ultralytics import YOLO

from src.utils.smart_logger import append_table_section


def _read_final_train_metrics(save_dir: Path) -> dict[str, Any]:
    """Extract best epoch and final loss/val metrics from Ultralytics results.csv."""
    csv_path = save_dir / "results.csv"
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}

    cleaned = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
    last = cleaned[-1]
    best = max(cleaned, key=lambda r: float(r.get("metrics/mAP50(B)", 0.0)))
    return {
        "epochs_run": int(float(last.get("epoch", len(cleaned)))),
        "best_epoch": int(float(best.get("epoch", 0))),
        "train_box_loss": round(float(last.get("train/box_loss", 0.0)), 4),
        "train_cls_loss": round(float(last.get("train/cls_loss", 0.0)), 4),
        "train_dfl_loss": round(float(last.get("train/dfl_loss", 0.0)), 4),
        "val_mAP50": round(float(best.get("metrics/mAP50(B)", 0.0)), 4),
        "val_mAP50_95": round(float(best.get("metrics/mAP50-95(B)", 0.0)), 4),
        "val_precision": round(float(best.get("metrics/precision(B)", 0.0)), 4),
        "val_recall": round(float(best.get("metrics/recall(B)", 0.0)), 4),
    }


def _safe_log_artifact(path: Path) -> None:
    """Log artifact to MLflow without crashing training on server permission mismatches."""
    try:
        mlflow.log_artifact(str(path))
    except Exception as exc:
        print(f"WARNING: MLflow artifact upload skipped for {path.name}: {exc}")


def train_and_log(
    data_yaml: Path,
    models: list[str],
    epochs: int,
    imgsz: int,
    batch: int,
    mlflow_uri: str,
) -> None:
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("EdgeDefect-Ops-NEU-DET")

    best_map50 = -1.0
    best_weight_path: Path | None = None

    train_val_rows: list[dict[str, Any]] = []
    test_summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for model_name in models:
        run_name = f"{Path(model_name).stem}_e{epochs}_b{batch}"
        with mlflow.start_run(run_name=run_name):
            train_kwargs = {
                "data": str(data_yaml),
                "epochs": epochs,
                "patience": 30,
                "imgsz": imgsz,
                "batch": batch,
                "device": 0,
                "amp": True,
                "optimizer": "auto",
                "cos_lr": True,
                "box": 7.5,
                # Grayscale steel surface augmentations (degrees=0.0 avoids box inflation)
                "hsv_h": 0.0,
                "hsv_s": 0.0,
                "hsv_v": 0.25,
                "flipud": 0.5,
                "fliplr": 0.5,
                "degrees": 0.0,
                "scale": 0.5,
                "mosaic": 0.8,
                "close_mosaic": min(20, max(5, epochs // 5)),
                "mixup": 0.0,
                "workers": 4,
                "project": "runs/detect",
                "name": run_name,
                "exist_ok": True,
            }
            mlflow.log_params(
                {
                    "base_model": model_name,
                    "epochs": epochs,
                    "imgsz": imgsz,
                    "batch": batch,
                    "optimizer": train_kwargs["optimizer"],
                    "box_gain": train_kwargs["box"],
                    "degrees": train_kwargs["degrees"],
                    "mosaic": train_kwargs["mosaic"],
                    "close_mosaic": train_kwargs["close_mosaic"],
                    "flipud": train_kwargs["flipud"],
                    "val_rect": False,
                }
            )

            t0 = time.perf_counter()
            model = YOLO(model_name)
            train_res = model.train(**train_kwargs)
            train_min = round((time.perf_counter() - t0) / 60.0, 2)

            save_dir = Path(train_res.save_dir)
            tv_stats = _read_final_train_metrics(save_dir)
            train_val_rows.append(
                {
                    "Run": run_name,
                    "Epochs Run": tv_stats.get("epochs_run", epochs),
                    "Best Epoch": tv_stats.get("best_epoch", "-"),
                    "Train Time (min)": train_min,
                    "Box Loss": tv_stats.get("train_box_loss", "-"),
                    "Cls Loss": tv_stats.get("train_cls_loss", "-"),
                    "Val P": tv_stats.get("val_precision", "-"),
                    "Val R": tv_stats.get("val_recall", "-"),
                    "Val mAP@50": tv_stats.get("val_mAP50", "-"),
                    "Val mAP@50-95": tv_stats.get("val_mAP50_95", "-"),
                }
            )

            best_ckpt = save_dir / "weights" / "best.pt"
            eval_model = YOLO(str(best_ckpt))
            # Use rect=False so held-out test metrics match square 640x640 ONNX/TensorRT engines
            metrics = eval_model.val(
                data=str(data_yaml),
                split="test",
                imgsz=imgsz,
                batch=batch,
                rect=False,
                device=0,
            )

            precision = float(metrics.box.mp)
            recall = float(metrics.box.mr)
            f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
            map50 = float(metrics.box.map50)
            map50_95 = float(metrics.box.map)

            log_dict: dict[str, float] = {
                "test_mAP50": map50,
                "test_mAP50_95": map50_95,
                "test_precision": precision,
                "test_recall": recall,
                "test_f1": f1,
            }

            class_row: dict[str, Any] = {"Run": run_name}
            per_class_summary: list[str] = []
            for cls_idx, ap50 in zip(metrics.box.ap_class_index, metrics.box.ap50):
                cls_name = str(eval_model.names[int(cls_idx)])
                ap50_val = float(ap50)
                log_dict[f"test_AP50_{cls_name}"] = ap50_val
                class_row[cls_name] = round(ap50_val, 4)
                per_class_summary.append(f"{cls_name}={ap50_val:.3f}")
            per_class_rows.append(class_row)

            test_summary_rows.append(
                {
                    "Run": run_name,
                    "Test Precision": round(precision, 4),
                    "Test Recall": round(recall, 4),
                    "Test F1": round(f1, 4),
                    "Test mAP@50": round(map50, 4),
                    "Test mAP@50-95": round(map50_95, 4),
                    "Promoted": "",
                }
            )

            mlflow.log_metrics(log_dict)
            _safe_log_artifact(best_ckpt)
            cm_path = save_dir / "confusion_matrix.png"
            if cm_path.exists():
                _safe_log_artifact(cm_path)

            print(
                f"[{run_name}] Test mAP@50={map50:.4f} | mAP@50-95={map50_95:.4f} | "
                f"P={precision:.4f} | R={recall:.4f} | F1={f1:.4f}"
            )
            if per_class_summary:
                print(f"[{run_name}] Per-Class AP@50: {', '.join(per_class_summary)}")

            if map50 > best_map50:
                best_map50 = map50
                best_weight_path = best_ckpt

    if best_weight_path is not None:
        dest = Path("models/best.pt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weight_path, dest)
        winner_run = best_weight_path.parent.parent.name
        for row in test_summary_rows:
            row["Promoted"] = "YES (best.pt)" if row["Run"] == winner_run else "no"
        print(f"Promoted best model ({best_weight_path}, mAP@50={best_map50:.4f}) -> {dest}")

    append_table_section(
        "Phase 2: Training & Validation Summary",
        train_val_rows,
        subtitle="Best validation epoch and final training losses extracted from Ultralytics runs.",
        csv_name="train_val_summary.csv",
    )
    append_table_section(
        "Phase 3: Held-Out Test Set Evaluation (rect=False)",
        test_summary_rows,
        subtitle="Evaluated on strictly unseen NEU-DET test split (270 images, 640x640 square).",
        csv_name="test_eval_summary.csv",
    )
    append_table_section(
        "Phase 3b: Per-Class Held-Out Test AP@50",
        per_class_rows,
        subtitle="Breakdown across all 6 steel surface defect classes to spot weak classes.",
        csv_name="test_per_class_ap50.csv",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("configs/neu_det.yaml"))
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolo11s.pt"])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--mlflow-uri", type=str, default="http://localhost:5000")
    args = parser.parse_args()

    train_and_log(args.data, args.models, args.epochs, args.imgsz, args.batch, args.mlflow_uri)
