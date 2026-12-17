"""Train YOLOv11n & YOLOv11s on NEU-DET with MLflow tracking and held-out test evaluation."""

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
        run_name = Path(model_name).stem
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "base_model": model_name,
                    "epochs": epochs,
                    "imgsz": imgsz,
                    "batch": batch,
                }
            )

            model = YOLO(model_name)
            train_res = model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                device=0,
                amp=True,
                patience=15,
                workers=4,
                project="runs/detect",
                name=run_name,
                exist_ok=True,
            )

            best_ckpt = Path(train_res.save_dir) / "weights" / "best.pt"
            eval_model = YOLO(str(best_ckpt))
            metrics = eval_model.val(data=str(data_yaml), split="test", imgsz=imgsz, device=0)

            precision = float(metrics.box.mp)
            recall = float(metrics.box.mr)
            f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
            map50 = float(metrics.box.map50)
            map50_95 = float(metrics.box.map)

            mlflow.log_metrics(
                {
                    "test_mAP50": map50,
                    "test_mAP50_95": map50_95,
                    "test_precision": precision,
                    "test_recall": recall,
                    "test_f1": f1,
                }
            )
            mlflow.log_artifact(str(best_ckpt))
            cm_path = Path(train_res.save_dir) / "confusion_matrix.png"
            if cm_path.exists():
                mlflow.log_artifact(str(cm_path))

            print(
                f"[{run_name}] Test mAP@50={map50:.4f} | P={precision:.4f} | "
                f"R={recall:.4f} | F1={f1:.4f}"
            )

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
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolo11s.pt"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--mlflow-uri", type=str, default="http://localhost:5000")
    args = parser.parse_args()

    train_and_log(args.data, args.models, args.epochs, args.imgsz, args.batch, args.mlflow_uri)
