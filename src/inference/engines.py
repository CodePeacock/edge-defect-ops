"""Unified inference wrapper supporting PyTorch, ONNX, TensorRT, and CI Mock backends."""

from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _preload_ort_cuda() -> None:
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
    except Exception:
        pass


class BaseDefectEngine(ABC):
    backend_name: str = "base"

    @abstractmethod
    def predict(self, image: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        """Run single-image inference; return (detections, inference_ms)."""

    def predict_batch(self, images: list[np.ndarray]) -> tuple[list[list[dict[str, Any]]], float]:
        """Default batched fallback; overridden by native batched engines."""
        t0 = time.perf_counter()
        all_dets = [self.predict(im)[0] for im in images]
        return all_dets, (time.perf_counter() - t0) * 1000.0


class UltralyticsEngine(BaseDefectEngine):
    def __init__(
        self,
        backend_name: str,
        model_path: str,
        imgsz: int,
        conf: float,
        device: str,
        iou: float = 0.45,
    ) -> None:
        _preload_ort_cuda()
        from ultralytics import YOLO

        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model artifact missing: {model_path}")

        self.backend_name = backend_name
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self._lock = threading.Lock()
        self.model = YOLO(model_path, task="detect")

        # Single warmup pass so first API request isn't penalized
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        with self._lock:
            self.model.predict(
                dummy,
                imgsz=imgsz,
                conf=conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )

    @staticmethod
    def _extract_detections(result: Any) -> list[dict[str, Any]]:
        detections: list[dict[str, Any]] = []
        names = result.names
        if result.boxes is None:
            return detections
        for box in result.boxes:
            cls_id = int(box.cls.item())
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": names.get(cls_id, str(cls_id)),
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                }
            )
        return detections

    def predict(self, image: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        # Serialize GPU/TensorRT execution context calls across FastAPI worker threads
        with self._lock:
            if self.device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            results = self.model.predict(
                image,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
            if self.device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            dets = self._extract_detections(results[0])
        return dets, round(elapsed_ms, 2)

    def predict_batch(self, images: list[np.ndarray]) -> tuple[list[list[dict[str, Any]]], float]:
        with self._lock:
            if self.device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            results = self.model.predict(
                images,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
            if self.device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            all_dets = [self._extract_detections(r) for r in results]
        return all_dets, round(elapsed_ms, 2)


class MockDefectEngine(BaseDefectEngine):
    """Lightweight deterministic engine for CPU-only CI and API unit tests."""

    backend_name = "mock"

    def predict(self, image: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        h, w = image.shape[:2]
        det = {
            "class_id": 5,
            "class_name": "scratches",
            "confidence": 0.91,
            "bbox_xyxy": [
                round(w * 0.1, 2),
                round(h * 0.1, 2),
                round(w * 0.5, 2),
                round(h * 0.5, 2),
            ],
        }
        return [det], 1.25


def create_engine(
    backend: str,
    model_path: str,
    imgsz: int,
    conf: float,
    device: str,
    iou: float = 0.45,
) -> BaseDefectEngine:
    backend_l = backend.lower()
    if backend_l == "mock":
        return MockDefectEngine()

    if not Path(model_path).exists():
        if os.getenv("ALLOW_MOCK_FALLBACK", "false").lower() == "true":
            logger.warning(
                "Model artifact '%s' missing; ALLOW_MOCK_FALLBACK=true -> using MockDefectEngine.",
                model_path,
            )
            return MockDefectEngine()
        raise FileNotFoundError(
            f"Model artifact missing: {model_path}. Download 'best.onnx' from GitHub Releases, "
            "run training/export, or set ALLOW_MOCK_FALLBACK=true for a smoke-test."
        )

    if backend_l in {"pytorch", "onnx", "tensorrt"}:
        return UltralyticsEngine(backend_l, model_path, imgsz, conf, device, iou=iou)
    raise ValueError(f"Unsupported INFERENCE_BACKEND: {backend}")
