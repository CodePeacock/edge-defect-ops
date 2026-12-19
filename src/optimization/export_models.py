"""Export best.pt to ONNX FP32 and TensorRT FP16 (b1, b8, dynamic) + INT8 (b1)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def export_all(weights: Path, data_yaml: Path, imgsz: int = 640, workspace_gb: int = 4) -> None:
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    out_dir = weights.parent
    model = YOLO(str(weights))

    print("1/5 Exporting ONNX (FP32, dynamic batch, simplified)...")
    onnx_out = Path(model.export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True))
    shutil.move(str(onnx_out), str(out_dir / "best.onnx"))

    print("2/5 Exporting TensorRT FP16 (batch=1)...")
    trt_fp16_b1 = Path(
        model.export(
            format="engine", imgsz=imgsz, half=True, batch=1, device=0, workspace=workspace_gb
        )
    )
    shutil.move(str(trt_fp16_b1), str(out_dir / "best_fp16_b1.engine"))

    print("3/5 Exporting TensorRT FP16 (batch=8, micro-batching)...")
    trt_fp16_b8 = Path(
        model.export(
            format="engine", imgsz=imgsz, half=True, batch=8, device=0, workspace=workspace_gb
        )
    )
    shutil.move(str(trt_fp16_b8), str(out_dir / "best_fp16_b8.engine"))

    print("4/5 Exporting TensorRT FP16 (dynamic batch 1..8 for API serving)...")
    trt_fp16_dyn = Path(
        model.export(
            format="engine",
            imgsz=imgsz,
            half=True,
            dynamic=True,
            batch=8,
            device=0,
            workspace=workspace_gb,
        )
    )
    shutil.move(str(trt_fp16_dyn), str(out_dir / "best_fp16_dyn.engine"))

    print("5/5 Exporting TensorRT INT8 (batch=1, calibrated on NEU-DET)...")
    trt_int8_b1 = Path(
        model.export(
            format="engine",
            imgsz=imgsz,
            int8=True,
            batch=1,
            data=str(data_yaml),
            device=0,
            workspace=workspace_gb,
        )
    )
    shutil.move(str(trt_int8_b1), str(out_dir / "best_int8_b1.engine"))

    print("All model artifacts exported successfully to:", out_dir.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("configs/neu_det.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    export_all(args.weights, args.data, args.imgsz)
