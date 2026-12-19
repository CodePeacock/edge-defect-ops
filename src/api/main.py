"""Async FastAPI inference service with non-blocking GPU worker and ephemeral edge archival."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile

from configs.settings import settings
from src.api.schemas import BatchPredictResponse, HealthResponse, PredictResponse
from src.inference.engines import BaseDefectEngine, create_engine
from src.pipeline.edge_archiver import EphemeralEdgeArchiver


class AppState:
    engine: BaseDefectEngine | None = None
    archiver: EphemeralEdgeArchiver | None = None
    start_time: float = time.time()


state = AppState()


async def _periodic_cloud_sync(interval_sec: int) -> None:
    while True:
        await asyncio.sleep(interval_sec)
        if state.archiver is not None:
            await asyncio.to_thread(state.archiver.sync_to_cloud)
            await asyncio.to_thread(state.archiver.enforce_buffer_limits)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.start_time = time.time()
    state.engine = create_engine(
        backend=settings.inference_backend,
        model_path=settings.model_path,
        imgsz=settings.imgsz,
        conf=settings.conf_threshold,
        device=settings.device,
        iou=settings.iou_threshold,
    )
    state.archiver = EphemeralEdgeArchiver(
        buffer_dir=settings.buffer_dir,
        max_mb=settings.buffer_max_mb,
        max_age_seconds=settings.buffer_max_age_seconds,
        sample_rate=settings.archive_sample_rate,
        s3_endpoint_url=settings.s3_endpoint_url,
        s3_access_key=settings.s3_access_key,
        s3_secret_key=settings.s3_secret_key,
        s3_bucket=settings.s3_bucket,
        s3_region=settings.s3_region,
    )
    sync_task = asyncio.create_task(_periodic_cloud_sync(settings.sync_interval_seconds))
    try:
        yield
    finally:
        sync_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sync_task


app = FastAPI(title="EdgeDefect-Ops API", version="0.1.0", lifespan=lifespan)


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=422, detail="Invalid or corrupted image file.")
    return img


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    buf_mb = state.archiver.current_buffer_mb() if state.archiver else 0.0
    return HealthResponse(
        status="ok",
        backend=state.engine.backend_name if state.engine else "uninitialized",
        gpu_name=gpu_name,
        buffer_usage_mb=buf_mb,
        buffer_cap_mb=settings.buffer_max_mb,
        uptime_seconds=round(time.time() - state.start_time, 1),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(
    background_tasks: BackgroundTasks, file: UploadFile = File(...)
) -> PredictResponse:
    if state.engine is None or state.archiver is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")

    raw = await file.read()
    image = _decode_image_bytes(raw)
    frame_id = uuid.uuid4().hex[:12]

    detections, inf_ms = await asyncio.to_thread(state.engine.predict, image)
    background_tasks.add_task(state.archiver.record_inference, frame_id, image, detections, inf_ms)

    return PredictResponse(
        frame_id=frame_id,
        backend=state.engine.backend_name,
        inference_ms=inf_ms,
        num_defects=len(detections),
        detections=detections,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(
    background_tasks: BackgroundTasks, files: list[UploadFile] = File(...)
) -> BatchPredictResponse:
    if state.engine is None or state.archiver is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    if not files:
        raise HTTPException(status_code=422, detail="At least one image is required.")

    images: list[np.ndarray] = []
    total_bytes = 0
    for f in files:
        raw = await f.read()
        total_bytes += len(raw)
        images.append(_decode_image_bytes(raw))

    batch_dets, total_ms = await asyncio.to_thread(state.engine.predict_batch, images)
    per_img_ms = round(total_ms / len(images), 2)
    fps = round(len(images) / max(total_ms / 1000.0, 1e-6), 1)
    mb_s = round((total_bytes / (1024 * 1024)) / max(total_ms / 1000.0, 1e-6), 2)

    responses: list[PredictResponse] = []
    for img, dets in zip(images, batch_dets):
        fid = uuid.uuid4().hex[:12]
        background_tasks.add_task(state.archiver.record_inference, fid, img, dets, per_img_ms)
        responses.append(
            PredictResponse(
                frame_id=fid,
                backend=state.engine.backend_name,
                inference_ms=per_img_ms,
                num_defects=len(dets),
                detections=dets,
            )
        )

    return BatchPredictResponse(
        backend=state.engine.backend_name,
        batch_size=len(images),
        total_inference_ms=total_ms,
        throughput_fps=fps,
        throughput_mb_s=mb_s,
        results=responses,
    )


@app.post("/archive/sync")
async def trigger_archive_sync() -> dict[str, int]:
    """Manual trigger useful for live demo recordings to inspect MinIO immediately."""
    if state.archiver is None:
        raise HTTPException(status_code=503, detail="Archiver not initialized.")
    return await asyncio.to_thread(state.archiver.sync_to_cloud)
