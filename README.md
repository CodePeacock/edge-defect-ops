# EdgeDefect-Ops: Real-Time Industrial Defect Inspection & TensorRT Benchmark Suite

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT%20FP16%2FINT8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20Serving-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![CI](https://img.shields.io/badge/CI-Ruff%20%2B%20Pytest-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

An end-to-end, containerized **Industrial Computer Vision & Edge MLOps** system for real-time steel surface defect inspection. Built to demonstrate production-grade inference optimization (**7.83× throughput speedup** and **94% P99 tail-latency reduction** on an 8 GB NVIDIA RTX 5060), non-blocking async serving, MLflow experiment tracking, and disk-safe ephemeral edge-to-S3 archival.

> **Demo Video:** *(Add your 90-second Loom / GIF link here)*

---

## System Architecture

```mermaid
flowchart LR
    A["High-Speed Line Simulator<br/>(stream_simulator.py)"] -->|Async HTTP POST| B["FastAPI Inference Service<br/>(Docker + NVIDIA GPU)"]
    B --> C{"Inference Engine<br/>(TensorRT FP16 / ONNX / PyTorch)"}
    C -->|Detections + Latency| B
    B -->|BackgroundTasks| D["Ephemeral Edge Archiver"]
    D -->|1. Purge raw temp file| E["Zero Disk Exhaustion"]
    D -->|2. Rolling local buffer<br/>Cap: 250 MB / 24h| F["Local NVMe Buffer"]
    D -->|3. Sampled images +<br/>Daily JSONL logs| G["RustFS (S3-Compatible)<br/>localhost:9001"]
    H["Training Pipeline<br/>(train_yolo.py)"] -->|Metrics, PR/F1, Weights| I["MLflow Tracking Server<br/>localhost:5000"]
```

---

## Verified Benchmark Results (NVIDIA GeForce RTX 5060, 8 GB VRAM)

Benchmarked on **270 held-out NEU-DET steel surface defect test images** (`imgsz=640`, 50 warmup passes, 500 CUDA-synchronized iterations, `YOLO11n` — 2.6M params, 6.4 GFLOPs):

| Backend | Batch | Mean Latency (ms/img) | P95 (ms/img) | P99 (ms/img) | Throughput (FPS) | Model Size (MB) | Peak GPU VRAM (MB)* | Test mAP@50 | Test Recall | Speedup vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (`best.pt`) | 1 | 10.24 | 32.90 | 33.53 | 97.6 | 5.26 | 1605 | 0.7708 | 0.7234 | 1.00× |
| ONNX Runtime CUDA (`best.onnx`) | 1 | 9.79 | 18.22 | 31.98 | 102.1 | 10.17 | 1584 | 0.7525 | 0.7119 | 1.05× |
| **TensorRT FP16 (`b1`)** | **1** | **2.62** | **4.13** | **4.38** | **381.6** | **7.04** | **1508** | **0.7496** | **0.7109** | **3.91×** |
| TensorRT INT8 (`b1`) | 1 | 3.17 | 4.56 | 4.67 | 315.6 | 28.98 | 1534 | 0.7377 | 0.7035 | 3.23× |
| **TensorRT FP16 (`b8`)** | **8** | **1.31** | **1.86** | **1.91** | **763.8** | **6.26** | **1662** | **0.7492** | **0.7104** | **7.83×** |

*\*`Peak GPU VRAM` is queried via `nvidia-smi` (includes desktop/WSL2 + CUDA context overhead). Isolated TensorRT `IExecutionContext` GPU footprints were **18 MiB (FP16 b1)**, **64 MiB (INT8 b1)**, and **73 MiB (FP16 b8)**.*

![Latency and FPS Benchmark Comparison](docs/benchmarks/latency_fps_comparison.png)

### Key Engineering Findings
1. **94% Tail-Latency Elimination:** On continuous manufacturing lines, P99 spikes cause dropped frames. Moving from PyTorch FP32 (`33.53 ms` P99) to TensorRT FP16 `b8` (`1.91 ms` P99) and `b1` (`4.38 ms` P99) stabilized real-time execution.
2. **Why TensorRT FP16 Outperformed INT8:** On a compact 2.6M-parameter `YOLO11n` model running on a Blackwell RTX 5060, INT8 Quantize/Dequantize (Q/DQ) reformatting overhead outweighed compute savings (`3.17 ms` & `28.98 MB` vs. FP16's `2.62 ms` & `7.04 MB`). **Production selection: Dynamic-batch TensorRT FP16 (`best_fp16_dyn.engine`, batch 1–8).**
3. **Negligible Quantization Loss:** Comparing apples-to-apples fixed `640×640` evaluation, ONNX FP32 (`0.7525` mAP@50) to TensorRT FP16 (`0.7496` mAP@50) lost only **0.0029 mAP@50**. *(PyTorch `.pt` validation defaults to rectangular batching `rect=True`, accounting for the `0.7708` baseline.)*

---

## Quick Start (One-Command Docker Compose)

### Option A: GPU Stack (Recommended — NVIDIA TensorRT)
```bash
git clone https://github.com/<your-username>/edge-defect-ops.git
cd edge-defect-ops

# Launch FastAPI (TensorRT GPU) + RustFS (S3) + MLflow
docker compose up --build -d
docker compose ps
```

### Option B: CPU-Only Stack (For Laptops / Non-GPU Machines)
```bash
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up --build -d
```

### Verify Live Service Health
```bash
curl -s http://localhost:8000/health | python -m json.tool
```
```json
{
  "status": "ok",
  "backend": "tensorrt",
  "gpu_name": "NVIDIA GeForce RTX 5060",
  "buffer_usage_mb": 6.628,
  "buffer_cap_mb": 250.0,
  "uptime_seconds": 4426.8
}
```

### Run High-Speed Stream Load Test & S3 Archival Sync
```bash
# Single-frame concurrent stream
python -m src.pipeline.stream_simulator --requests 120 --concurrency 8 --batch-size 1

# Micro-batched line stream (8 frames/request)
python -m src.pipeline.stream_simulator --requests 30 --concurrency 4 --batch-size 8

# Trigger immediate S3 sync (sampled defect images + compact daily JSONL metadata)
curl -s -X POST http://localhost:8000/archive/sync
```

| Service | Local URL | Purpose |
| :--- | :--- | :--- |
| **FastAPI Swagger Docs** | `http://localhost:8000/docs` | Interactive `/predict`, `/predict/batch`, `/health`, `/archive/sync` |
| **MLflow Tracking UI** | `http://localhost:5000` | Experiment comparison (`mAP@50`, Precision, Recall, F1, Confusion Matrix) |
| **RustFS S3 Console** | `http://localhost:9001` | Inspect archived defect snapshots & daily JSONL logs (`admin` / `supersecretpassword`) |

---

## Full End-to-End Reproduction (From Raw Dataset)

1. **Install environment (CUDA 12.8 for RTX 50-series / Blackwell):**
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -e ".[dev]"
   ```
2. **Download NEU-DET** (Kaggle: `kaustubhdikshit/neu-surface-defect-database`) into `data/raw/neu_det/`.
3. **Run ETL, Training, Export & Benchmarking:**
   ```bash
   python -m src.data_prep.prepare_neu_det
   docker compose up -d mlflow
   python -m src.training.train_yolo --epochs 60 --batch 16
   python -m src.optimization.export_models
   python -c "from ultralytics import YOLO; import shutil; m=YOLO('models/best.pt'); p=m.export(format='engine', imgsz=640, half=True, dynamic=True, batch=8, device=0, workspace=4); shutil.move(p, 'models/best_fp16_dyn.engine')"
   python -m src.optimization.benchmark --warmup 50 --iterations 500
   ```
4. **Run Linter & Automated Unit Tests:**
   ```bash
   ruff check src tests
   pytest -v
   ```

---

## Real-World Engineering Challenges Solved

* **Silent ONNX Runtime CPU Fallback (CUDA 13 vs. 12.8):** `onnxruntime-gpu>=1.27` targets CUDA 13 and silently fell back to CPU (`23.2 ms`) on CUDA 12.8. Pinned `onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27`, preloaded CUDA/cuDNN libraries via `ort.preload_dlls()`, and added a fail-loud GPU assertion in `benchmark.py`.
* **Double TensorRT Context Allocation:** Running `predict()` and `val()` on the same `YOLO` object loaded the `.engine` file twice in VRAM. Refactored `benchmark.py` to explicitly free the inference context (`del model; gc.collect(); torch.cuda.empty_cache()`) before validation.
* **Vendor-Agnostic S3 Decoupling:** When `minio/minio` was removed from Docker Hub, swapping to **`rustfs/rustfs:latest`** in `docker-compose.yml` required **zero Python code changes** because `EphemeralEdgeArchiver` speaks standard S3 via `boto3`.
* **Non-Root Container Hardening:** Resolved Ubuntu 24.04 UID 1000 collisions and eliminated runtime Ultralytics `AutoUpdate` stalls by pinning `tensorrt>=10.0.0` directly in `pyproject.toml`.

---

## Repository Structure

```text
edge-defect-ops/
├── .github/workflows/ci.yml        # Ruff linting + CPU Pytest CI
├── configs/
│   ├── neu_det.yaml                # Auto-generated YOLO dataset config
│   └── settings.py                 # Pydantic environment settings
├── docs/benchmarks/                # Verified results.md, results.csv & PNG chart
├── src/
│   ├── data_prep/prepare_neu_det.py
│   ├── training/train_yolo.py
│   ├── optimization/
│   │   ├── export_models.py
│   │   └── benchmark.py
│   ├── inference/engines.py        # PyTorch / ONNX / TensorRT / Mock abstraction
│   ├── pipeline/
│   │   ├── edge_archiver.py        # Raw purge, rolling buffer & S3 sync
│   │   └── stream_simulator.py     # Async httpx load generator
│   └── api/
│       ├── main.py                 # FastAPI lifespan, async worker & routes
│       └── schemas.py              # Typed Pydantic contracts
├── tests/                          # ETL, archiver eviction & API unit tests
├── Dockerfile
├── docker-compose.yml              # GPU TensorRT + RustFS + MLflow
├── docker-compose.cpu.yml          # CPU-only override for non-GPU hosts
└── pyproject.toml
```
