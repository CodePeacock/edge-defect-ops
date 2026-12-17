from pydantic import BaseModel


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


class PredictResponse(BaseModel):
    frame_id: str
    backend: str
    inference_ms: float
    num_defects: int
    detections: list[Detection]


class BatchPredictResponse(BaseModel):
    backend: str
    batch_size: int
    total_inference_ms: float
    throughput_fps: float
    throughput_mb_s: float
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    backend: str
    gpu_name: str
    buffer_usage_mb: float
    buffer_cap_mb: float
    uptime_seconds: float
