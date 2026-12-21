"""Benchmark PyTorch FP32 vs ONNX Runtime vs TensorRT FP16/INT8 on held-out NEU-DET test images."""

from __future__ import annotations

import argparse
import gc
import subprocess
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.utils.smart_logger import append_table_section

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_gpu_vram_mb() -> float:
    """Query actual GPU memory used (captures PyTorch, ORT, and TensorRT allocations)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**2)
        return 0.0


def load_test_images(test_img_dir: Path, limit: int = 64) -> list[np.ndarray]:
    paths = sorted(
        p for p in test_img_dir.glob("*") if p.suffix.lower() in {".jpg", ".png", ".bmp"}
    )
    if not paths:
        raise FileNotFoundError(f"No test images found in {test_img_dir}")
    imgs = [cv2.imread(str(p)) for p in paths[:limit]]
    return [im for im in imgs if im is not None]


def _preload_ort_cuda() -> None:
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
    except Exception:
        pass


def benchmark_artifact(
    label: str,
    model_path: Path,
    batch_size: int,
    test_images: list[np.ndarray],
    data_yaml: Path,
    imgsz: int,
    warmup: int,
    iterations: int,
) -> dict:
    print(f"\nBenchmarking {label} ({model_path.name}, batch={batch_size})...")
    file_size_mb = model_path.stat().st_size / (1024**2)

    if model_path.suffix == ".onnx":
        _preload_ort_cuda()
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                f"ONNX Runtime CUDAExecutionProvider unavailable (got {providers}). "
                "Install 'onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27' to match CUDA 12.8."
            )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = YOLO(str(model_path), task="detect")
    baseline_vram = get_gpu_vram_mb()

    batches = [
        [test_images[(i + k) % len(test_images)] for k in range(batch_size)]
        for i in range(0, len(test_images), batch_size)
    ]

    for w in range(warmup):
        _ = model.predict(batches[w % len(batches)], imgsz=imgsz, device=0, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latencies_ms_per_img: list[float] = []
    peak_vram = baseline_vram

    for it in range(iterations):
        batch_imgs = batches[it % len(batches)]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.predict(batch_imgs, imgsz=imgsz, device=0, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms_per_img.append(elapsed_ms / batch_size)
        if it % 50 == 0:
            peak_vram = max(peak_vram, get_gpu_vram_mb())

    arr = np.array(latencies_ms_per_img, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    p99_ms = float(np.percentile(arr, 99))
    fps = 1000.0 / max(mean_ms, 1e-6)

    # Free the predict backend BEFORE running val() so TensorRT does not load twice
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    val_model = YOLO(str(model_path), task="detect")
    val_metrics = val_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch_size,
        rect=False,
        device=0,
        verbose=False,
    )
    map50 = float(val_metrics.box.map50)
    recall = float(val_metrics.box.mr)

    del val_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "Backend": label,
        "Batch": batch_size,
        "Mean Latency (ms/img)": round(mean_ms, 2),
        "P95 (ms/img)": round(p95_ms, 2),
        "P99 (ms/img)": round(p99_ms, 2),
        "Throughput (FPS)": round(fps, 1),
        "Model Size (MB)": round(file_size_mb, 2),
        "Peak GPU VRAM (MB)": round(peak_vram, 0),
        "Test mAP@50": round(map50, 4),
        "Test Recall": round(recall, 4),
    }


def save_outputs(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # Compute speedup relative to PyTorch FP32 (row 0)
    base_fps = df.loc[0, "Throughput (FPS)"]
    df["Speedup vs FP32"] = (df["Throughput (FPS)"] / base_fps).map(lambda x: f"{x:.2f}x")

    # 1. Markdown report
    md_path = out_dir / "results.md"
    md_lines = [
        f"# EdgeDefect-Ops Benchmark Results ({gpu_name})",
        "",
        (
            "Measured on held-out NEU-DET steel defect test images "
            "(`imgsz=640`, 50 warmup passes, 500 CUDA-synced iterations)."
        ),
        "",
        df.to_markdown(index=False),
        "",
    ]
    md_path.write_text("\n".join(md_lines))
    df.to_csv(out_dir / "results.csv", index=False)

    # 2. Side-by-side light-mode comparison chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    labels = df["Backend"].tolist()
    colors = ["#64748B", "#2563EB", "#0D9488", "#059669", "#1D4ED8"][: len(labels)]

    # Latency bar chart
    bars1 = ax1.bar(labels, df["Mean Latency (ms/img)"], color=colors, width=0.55)
    ax1.set_title("Mean Latency per Image (Lower is Better)", fontweight="bold", color="#0F172A")
    ax1.set_ylabel("Latency (ms / image)")
    ax1.tick_params(axis="x", rotation=18, labelsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)
    for b in bars1:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.2,
            f"{b.get_height():.2f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Throughput bar chart
    bars2 = ax2.bar(labels, df["Throughput (FPS)"], color=colors, width=0.55)
    ax2.set_title("Inference Throughput (Higher is Better)", fontweight="bold", color="#0F172A")
    ax2.set_ylabel("Frames Per Second (FPS)")
    ax2.tick_params(axis="x", rotation=18, labelsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    for b in bars2:
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 4,
            f"{b.get_height():.0f} FPS",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"YOLOv11 Edge Optimization Benchmarks — {gpu_name}",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )
    plt.tight_layout()
    chart_path = out_dir / "latency_fps_comparison.png"
    plt.savefig(chart_path, dpi=200, facecolor="#FFFFFF")
    plt.close()

    print(f"\nSaved Markdown table -> {md_path}")
    print(f"Saved comparison chart -> {chart_path}")
    print("\n" + df.to_markdown(index=False))

    append_table_section(
        f"Phase 4: Export & Hardware Benchmarks ({gpu_name})",
        df.to_dict(orient="records"),
        subtitle="Measured on held-out NEU-DET test set (imgsz=640, rect=False, CUDA-synced).",
        csv_name="benchmark_summary.csv",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--test-images", type=Path, default=Path("data/processed/neu_det/images/test")
    )
    parser.add_argument("--data", type=Path, default=Path("configs/neu_det.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/benchmarks"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()

    test_images = load_test_images(args.test_images)
    targets = [
        ("PyTorch FP32 (b1)", args.models_dir / "best.pt", 1),
        ("ONNX Runtime (b1)", args.models_dir / "best.onnx", 1),
        ("TensorRT FP16 (b1)", args.models_dir / "best_fp16_b1.engine", 1),
        ("TensorRT INT8 (b1)", args.models_dir / "best_int8_b1.engine", 1),
        ("TensorRT FP16 (b8)", args.models_dir / "best_fp16_b8.engine", 8),
    ]

    rows = []
    for label, path, batch_sz in targets:
        if not path.exists():
            print(f"Skipping {label}: {path} not found.")
            continue
        rows.append(
            benchmark_artifact(
                label,
                path,
                batch_sz,
                test_images,
                args.data,
                args.imgsz,
                args.warmup,
                args.iterations,
            )
        )

    if not rows:
        raise RuntimeError("No exported model artifacts found. Run export_models.py first.")

    save_outputs(pd.DataFrame(rows), args.out_dir)


if __name__ == "__main__":
    main()
