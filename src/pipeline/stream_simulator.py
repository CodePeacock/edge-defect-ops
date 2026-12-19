"""High-speed async camera stream simulator for load-testing EdgeDefect-Ops FastAPI."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np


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
    print("\n=== Stream Simulator Report ===")
    print(f"Endpoint:         {endpoint}")
    print(f"Frames Processed: {total_frames} (Failed requests: {failed})")
    print(f"Elapsed Time:     {elapsed:.2f} s")
    print(
        f"Throughput:       {total_frames / max(elapsed, 1e-6):.1f} FPS | "
        f"{(total_bytes / (1024**2)) / max(elapsed, 1e-6):.2f} MB/s"
    )
    print(
        f"End-to-End Lat:   mean={np.mean(arr):.2f} ms | p95={np.percentile(arr, 95):.2f} ms | "
        f"p99={np.percentile(arr, 99):.2f} ms"
    )

    # Persist predictions AFTER load test so disk I/O never skews throughput
    if save_results is not None and saved_records:
        unique_by_path: dict[str, dict[str, Any]] = {}
        for rec in saved_records:
            unique_by_path[rec["image_path"]] = rec
        save_results.parent.mkdir(parents=True, exist_ok=True)
        with save_results.open("w", encoding="utf-8") as fh:
            for rec in sorted(unique_by_path.values(), key=lambda r: r["filename"]):
                fh.write(json.dumps(rec) + "\n")
        print(f"Saved {len(unique_by_path)} unique image predictions -> {save_results}")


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
