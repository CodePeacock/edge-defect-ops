"""High-speed async camera stream simulator for load-testing EdgeDefect-Ops FastAPI."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import httpx
import numpy as np


async def run_load_test(
    url: str, image_dir: Path, total_requests: int, concurrency: int, batch_size: int
) -> None:
    img_paths = sorted(
        p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".png", ".bmp"}
    )
    if not img_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    payloads = [(p.name, p.read_bytes()) for p in img_paths[:100]]
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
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
                    name, data = payloads[idx % len(payloads)]
                    total_bytes += len(data)
                    resp = await client.post(endpoint, files={"file": (name, data, "image/jpeg")})
                else:
                    files = []
                    for k in range(batch_size):
                        name, data = payloads[(idx * batch_size + k) % len(payloads)]
                        total_bytes += len(data)
                        files.append(("files", (name, data, "image/jpeg")))
                    resp = await client.post(endpoint, files=files)
                resp.raise_for_status()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument(
        "--image-dir", type=Path, default=Path("data/processed/neu_det/images/test")
    )
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    asyncio.run(
        run_load_test(args.url, args.image_dir, args.requests, args.concurrency, args.batch_size)
    )
