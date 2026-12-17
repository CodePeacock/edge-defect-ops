# EdgeDefect-Ops Benchmark Results (NVIDIA GeForce RTX 5060)

Measured on held-out NEU-DET steel defect test images (`imgsz=640`, 50 warmup passes, 500 CUDA-synced iterations).

| Backend            |   Batch |   Mean Latency (ms/img) |   P95 (ms/img) |   P99 (ms/img) |   Throughput (FPS) |   Model Size (MB) |   Peak GPU VRAM (MB) |   Test mAP@50 |   Test Recall | Speedup vs FP32   |
|:-------------------|--------:|------------------------:|---------------:|---------------:|-------------------:|------------------:|---------------------:|--------------:|--------------:|:------------------|
| PyTorch FP32 (b1)  |       1 |                   10.24 |          32.9  |          33.53 |               97.6 |              5.26 |                 1605 |        0.7708 |        0.7234 | 1.00x             |
| ONNX Runtime (b1)  |       1 |                    9.79 |          18.22 |          31.98 |              102.1 |             10.17 |                 1584 |        0.7525 |        0.7119 | 1.05x             |
| TensorRT FP16 (b1) |       1 |                    2.62 |           4.13 |           4.38 |              381.6 |              7.04 |                 1508 |        0.7496 |        0.7109 | 3.91x             |
| TensorRT INT8 (b1) |       1 |                    3.17 |           4.56 |           4.67 |              315.6 |             28.98 |                 1534 |        0.7377 |        0.7035 | 3.23x             |
| TensorRT FP16 (b8) |       8 |                    1.31 |           1.86 |           1.91 |              763.8 |              6.26 |                 1662 |        0.7492 |        0.7104 | 7.83x             |
