from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Inference settings
    inference_backend: str = "onnx"  # pytorch | onnx | tensorrt | mock
    model_path: str = "models/best.onnx"
    imgsz: int = 640
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    device: str = "0"  # "0" for RTX 5060, "cpu" for CPU fallback

    # Ephemeral edge buffer limits
    buffer_dir: Path = Path("/tmp/edge_buffer")
    buffer_max_mb: float = 250.0
    buffer_max_age_seconds: int = 86400  # 24h (override to 120 in demo mode)
    archive_sample_rate: float = 0.20  # Randomly sample 20% of buffered images on sync
    sync_interval_seconds: int = 3600  # Hourly cloud archival

    # MinIO / S3 storage
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "admin"
    s3_secret_key: str = "supersecretpassword"
    s3_bucket: str = "edge-defect-archive"
    s3_region: str = "us-east-1"


settings = Settings()
