"""Ephemeral edge storage manager: rolling local buffer, strict disk cap, and MinIO/S3 archival."""

from __future__ import annotations

import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import cv2
import numpy as np
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)


class EphemeralEdgeArchiver:
    def __init__(
        self,
        buffer_dir: Path,
        max_mb: float,
        max_age_seconds: int,
        sample_rate: float,
        s3_endpoint_url: str,
        s3_access_key: str,
        s3_secret_key: str,
        s3_bucket: str,
        s3_region: str = "us-east-1",
        s3_client: Any | None = None,
    ) -> None:
        self.buffer_dir = Path(buffer_dir)
        self.images_dir = self.buffer_dir / "images"
        self.meta_dir = self.buffer_dir / "metadata"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        self.max_bytes = int(max_mb * 1024 * 1024)
        self.max_age_seconds = max_age_seconds
        self.sample_rate = sample_rate
        self.s3_bucket = s3_bucket

        self.s3 = s3_client or boto3.client(
            "s3",
            endpoint_url=s3_endpoint_url,
            aws_access_key_id=s3_access_key,
            aws_secret_access_key=s3_secret_key,
            region_name=s3_region,
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self.s3.head_bucket(Bucket=self.s3_bucket)
        except Exception:
            try:
                self.s3.create_bucket(Bucket=self.s3_bucket)
            except Exception as exc:
                logger.warning("MinIO/S3 unavailable on startup (will retry on sync): %s", exc)

    def current_buffer_mb(self) -> float:
        total = sum(p.stat().st_size for p in self.images_dir.glob("*") if p.is_file())
        return round(total / (1024 * 1024), 3)

    def record_inference(
        self,
        frame_id: str,
        image: np.ndarray,
        detections: list[dict[str, Any]],
        inference_ms: float,
        raw_temp_path: Path | None = None,
    ) -> None:
        """Delete raw temp payload immediately, buffer annotated defect image, and log JSONL metadata."""
        try:
            now = datetime.now(UTC)
            record = {
                "timestamp": now.isoformat(),
                "frame_id": frame_id,
                "num_defects": len(detections),
                "detections": detections,
                "inference_ms": inference_ms,
            }
            meta_file = self.meta_dir / f"{now.strftime('%Y-%m-%d')}.jsonl"
            with meta_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

            if detections:
                annotated = image.copy()
                for det in detections:
                    x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        annotated,
                        f"{det['class_name']} {det['confidence']:.2f}",
                        (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        1,
                    )
                out_img = self.images_dir / f"{int(time.time() * 1000)}_{frame_id}.jpg"
                cv2.imwrite(str(out_img), annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.enforce_buffer_limits()
        finally:
            if raw_temp_path is not None and raw_temp_path.exists():
                raw_temp_path.unlink(missing_ok=True)

    def enforce_buffer_limits(self) -> int:
        """Purge expired images first, then oldest images until disk usage <= max_bytes."""
        removed = 0
        now = time.time()
        files = sorted(
            (p for p in self.images_dir.glob("*") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )

        # 1. Age-based rolling window purge
        surviving: list[Path] = []
        for path in files:
            if now - path.stat().st_mtime > self.max_age_seconds:
                path.unlink(missing_ok=True)
                removed += 1
            else:
                surviving.append(path)

        # 2. Disk-cap purge (oldest first)
        total_bytes = sum(p.stat().st_size for p in surviving)
        for path in surviving:
            if total_bytes <= self.max_bytes:
                break
            size = path.stat().st_size
            path.unlink(missing_ok=True)
            total_bytes -= size
            removed += 1

        return removed

    def sync_to_cloud(self) -> dict[str, int]:
        """Upload random sample of buffered defect images + compact daily JSONL metadata to S3/MinIO."""
        uploaded_images = 0
        uploaded_meta = 0
        date_prefix = datetime.now(UTC).strftime("%Y-%m-%d")

        buffered = [p for p in self.images_dir.glob("*.jpg") if p.is_file()]
        if buffered:
            sample_k = max(1, int(round(len(buffered) * self.sample_rate)))
            for img_path in random.sample(buffered, min(sample_k, len(buffered))):
                key = f"sampled_images/{date_prefix}/{img_path.name}"
                try:
                    self.s3.upload_file(str(img_path), self.s3_bucket, key)
                    uploaded_images += 1
                except (BotoCoreError, ClientError) as exc:
                    logger.warning("Failed uploading image %s: %s", img_path.name, exc)

        for meta_file in self.meta_dir.glob("*.jsonl"):
            key = f"metadata/{meta_file.name}"
            try:
                self.s3.upload_file(str(meta_file), self.s3_bucket, key)
                uploaded_meta += 1
            except (BotoCoreError, ClientError) as exc:
                logger.warning("Failed uploading metadata %s: %s", meta_file.name, exc)

        return {"uploaded_images": uploaded_images, "uploaded_meta": uploaded_meta}
