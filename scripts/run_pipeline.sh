#!/usr/bin/env bash
set -euo pipefail

# Configurable overrides (example: MODELS="yolo11n.pt yolo11s.pt" EPOCHS=120 BATCH=16 ./scripts/run_pipeline.sh)
MODELS="${MODELS:-yolo11n.pt yolo11s.pt}"
EPOCHS="${EPOCHS:-120}"
BATCH="${BATCH:-16}"
WARMUP="${WARMUP:-50}"
ITERATIONS="${ITERATIONS:-500}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if ! command -v uv > /dev/null 2>&1; then
    echo "ERROR: uv is not installed. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

if [[ ! -d ".venv" ]]; then
    echo "Creating Python 3.11 virtual environment with uv..."
    uv venv --python 3.11 .venv
fi

# Use uv-managed venv binaries directly (no activation needed, or source .venv/bin/activate)
export VIRTUAL_ENV="$PROJECT_DIR/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
export PIPELINE_REPORT_PATH="results/logs/pipeline_report_${RUN_ID}.md"
PRED_JSONL="results/api_predictions_${RUN_ID}.jsonl"
MLFLOW_PID=""

cleanup() {
    if [[ -n "$MLFLOW_PID" ]] && kill -0 "$MLFLOW_PID" 2> /dev/null; then
        echo "[Cleanup] Stopping temporary local MLflow server (PID $MLFLOW_PID)..."
        kill "$MLFLOW_PID" || true
    fi
}
trap cleanup EXIT

echo "================================================================="
echo " EdgeDefect-Ops Full Automated Pipeline | Run ID: $RUN_ID"
echo " Smart Tabulated Log: $PIPELINE_REPORT_PATH"
echo "================================================================="

# Initialize clean smart report header
uv run --no-sync python -c "from src.utils.smart_logger import init_report; init_report()"

echo -e "\n[1/9] Verifying GPU, CUDA 12.8, TensorRT & ONNX Runtime..."
uv run --no-sync python -c "import torch, tensorrt, onnxruntime as ort; ort.preload_dlls(); \
print('Torch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0)); \
print('TRT:', tensorrt.__version__, '| ORT:', ort.__version__, ort.get_available_providers())"

echo -e "\n[2/9] Preparing stratified NEU-DET YOLO dataset..."
uv run --no-sync python -m src.data_prep.prepare_neu_det

echo -e "\n[3/9] Starting temporary local MLflow server on :5000 (writable ./mlruns)..."
docker compose down > /dev/null 2>&1 || true
mkdir -p mlruns
uv run --no-sync mlflow server --host 0.0.0.0 --port 5000 \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlruns > results/logs/mlflow_server.log 2>&1 &
MLFLOW_PID=$!

for i in $(seq 1 30); do
    if curl -sf http://localhost:5000 > /dev/null 2>&1; then
        echo "MLflow is ready on http://localhost:5000"
        break
    fi
    sleep 1
done

echo -e "\n[4/9] Training & Evaluating Models ($MODELS | epochs=$EPOCHS | batch=$BATCH)..."
# shellcheck disable=SC2086
uv run --no-sync python -m src.training.train_yolo --models $MODELS --epochs "$EPOCHS" --batch "$BATCH"

echo -e "\nStopping local MLflow so Docker Compose can bind :5000 cleanly..."
kill "$MLFLOW_PID" || true
wait "$MLFLOW_PID" 2> /dev/null || true
MLFLOW_PID=""

echo -e "\n[5/9] Exporting ONNX & TensorRT engines (FP16 b1/b8/dyn + INT8 b1)..."
uv run --no-sync python -m src.optimization.export_models

echo -e "\n[6/9] Running CUDA-synchronized GPU benchmarks..."
uv run --no-sync python -m src.optimization.benchmark --warmup "$WARMUP" --iterations "$ITERATIONS"

echo -e "\n[7/9] Running Ruff lint & Pytest CI checks..."
uv run --no-sync ruff check src tests
uv run --no-sync pytest -v

echo -e "\n[8/9] Launching full Docker Compose GPU stack & waiting for /health..."
docker compose up --build -d
for i in $(seq 1 60); do
    if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
        echo "API Healthy:"
        curl -s http://localhost:8000/health | uv run --no-sync python -m json.tool
        break
    fi
    sleep 2
done

echo -e "\n[9/9] Running Live API Load Tests (batch=1 full test set + batch=8) & S3 Sync..."
uv run --no-sync python -m src.pipeline.stream_simulator \
    --requests 270 --concurrency 8 --batch-size 1 --max-images 0 \
    --save-results "$PRED_JSONL"

uv run --no-sync python -m src.pipeline.stream_simulator \
    --requests 30 --concurrency 4 --batch-size 8

echo "Triggering RustFS S3 archival sync:"
curl -s -X POST http://localhost:8000/archive/sync | uv run --no-sync python -m json.tool

echo "================================================================="
echo " PIPELINE COMPLETE!"
echo " Tabulated Report: $PIPELINE_REPORT_PATH"
echo " Latest Copy:      results/logs/latest_report.md"
echo "================================================================="
cat results/logs/latest_report.md

echo -e "\nLaunching Post-Inference Ground Truth vs. Prediction GUI..."
uv run --no-sync python -m src.visualization.inspect_gui --results "$PRED_JSONL"
