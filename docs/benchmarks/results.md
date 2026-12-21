# EdgeDefect-Ops Benchmark Results (NVIDIA GeForce RTX 5060)

Measured on held-out NEU-DET steel defect test images (`imgsz=640`, 50 warmup passes, 500 CUDA-synced iterations).

| Backend            |   Batch |   Mean Latency (ms/img) |   P95 (ms/img) |   P99 (ms/img) |   Throughput (FPS) |   Model Size (MB) |   Peak GPU VRAM (MB) |   Test mAP@50 |   Test Recall | Speedup vs FP32   |
|:-------------------|--------:|------------------------:|---------------:|---------------:|-------------------:|------------------:|---------------------:|--------------:|--------------:|:------------------|
| PyTorch FP32 (b1)  |       1 |                   10.18 |          36.29 |          38.43 |               98.2 |              5.26 |                 1264 |        0.759  |        0.7333 | 1.00x             |
| ONNX Runtime (b1)  |       1 |                   23.66 |          34.19 |          35.14 |               42.3 |             10.17 |                 1176 |        0.7592 |        0.7331 | 0.43x             |
| TensorRT FP16 (b1) |       1 |                    2.29 |           3.95 |           4.08 |              437.1 |              7    |                 1260 |        0.7588 |        0.7284 | 4.45x             |
| TensorRT INT8 (b1) |       1 |                    2.65 |           4.21 |           4.4  |              378   |             28.92 |                 1284 |        0.7423 |        0.6924 | 3.85x             |
| TensorRT FP16 (b8) |       8 |                    1.21 |           1.71 |           1.81 |              827.4 |              6.43 |                 1412 |        0.7591 |        0.7296 | 8.43x             |
