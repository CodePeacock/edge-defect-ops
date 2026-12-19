"""Train YOLOv11 models on NEU-DET with industrial augmentations and per-class MLflow logging."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mlflow
from ultralytics import YOLO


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
                "optimizer": "AdamW",
                "lr0": 0.001,
                "lrf": 0.01,
                "cos_lr": True,
                "weight_decay": 0.0005,
                "box": 10.0,
                # Grayscale steel surface augmentations (avoid RGB jitter & box fragmentation)
                "hsv_h": 0.0,
                "hsv_s": 0.0,
                "hsv_v": 0.25,
                "flipud": 0.5,
                "fliplr": 0.5,
                "degrees": 10.0,
                "scale": 0.35,
                "mosaic": 0.5,
                "close_mosaic": min(30, max(5, epochs // 5)),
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
                    "lr0": train_kwargs["lr0"],
                    "box_gain": train_kwargs["box"],
                    "mosaic": train_kwargs["mosaic"],
                    "close_mosaic": train_kwargs["close_mosaic"],
                    "flipud": train_kwargs["flipud"],
                    "val_rect": False,
                }
            )

            model = YOLO(model_name)
            train_res = model.train(**train_kwargs)

            best_ckpt = Path(train_res.save_dir) / "weights" / "best.pt"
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

            per_class_summary: list[str] = []
            for cls_idx, ap50 in zip(metrics.box.ap_class_index, metrics.box.ap50):
                cls_name = str(eval_model.names[int(cls_idx)])
                ap50_val = float(ap50)
                log_dict[f"test_AP50_{cls_name}"] = ap50_val
                per_class_summary.append(f"{cls_name}={ap50_val:.3f}")

            mlflow.log_metrics(log_dict)
            mlflow.log_artifact(str(best_ckpt))
            cm_path = Path(train_res.save_dir) / "confusion_matrix.png"
            if cm_path.exists():
                mlflow.log_artifact(str(cm_path))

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
        print(f"Promoted best model ({best_weight_path}, mAP@50={best_map50:.4f}) -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("configs/neu_det.yaml"))
    parser.add_argument("--models", nargs="+", default=["yolo11s.pt", "yolo11m.pt"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--mlflow-uri", type=str, default="http://localhost:5000")
    args = parser.parse_args()

    train_and_log(args.data, args.models, args.epochs, args.imgsz, args.batch, args.mlflow_uri)
