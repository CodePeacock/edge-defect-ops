import time
from unittest.mock import MagicMock

import numpy as np

from src.pipeline.edge_archiver import EphemeralEdgeArchiver


def test_ephemeral_archiver_purges_raw_and_enforces_cap(tmp_path):
    mock_s3 = MagicMock()
    archiver = EphemeralEdgeArchiver(
        buffer_dir=tmp_path / "buf",
        max_mb=0.01,  # ~10 KB cap to trigger eviction quickly
        max_age_seconds=3600,
        sample_rate=1.0,
        s3_endpoint_url="http://localhost:9000",
        s3_access_key="k",
        s3_secret_key="s",
        s3_bucket="test-bucket",
        s3_client=mock_s3,
    )

    dummy_raw = tmp_path / "raw_payload.bin"
    dummy_raw.write_bytes(b"x" * 1024)
    img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    dets = [
        {"class_id": 0, "class_name": "crazing", "confidence": 0.9, "bbox_xyxy": [10, 10, 80, 80]}
    ]

    for i in range(4):
        archiver.record_inference(
            f"f{i}", img, dets, 2.5, raw_temp_path=dummy_raw if i == 0 else None
        )
        time.sleep(0.02)

    assert not dummy_raw.exists()
    assert archiver.current_buffer_mb() <= 0.011

    sync_res = archiver.sync_to_cloud()
    assert sync_res["uploaded_meta"] >= 1
    assert mock_s3.upload_file.called
