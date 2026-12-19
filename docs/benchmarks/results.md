# EdgeDefect-Ops Benchmark Results (NVIDIA GeForce RTX 5060)

Measured on held-out NEU-DET steel defect test images (`imgsz=640`, 50 warmup passes, 500 CUDA-synced iterations).

| Backend            |   Batch |   Mean Latency (ms/img) |   P95 (ms/img) |   P99 (ms/img) |   Throughput (FPS) |   Model Size (MB) |   Peak GPU VRAM (MB) |   Test mAP@50 |   Test Recall | Speedup vs FP32   |
|:-------------------|--------:|------------------------:|---------------:|---------------:|-------------------:|------------------:|---------------------:|--------------:|--------------:|:------------------|
| PyTorch FP32 (b1)  |       1 |                   12.45 |          27.63 |          38.86 |               80.3 |             38.66 |                 1442 |        0.7035 |        0.6802 | 1.00x             |
| ONNX Runtime (b1)  |       1 |                   18.55 |          33.02 |          34.24 |               53.9 |             76.72 |                 1775 |        0.7034 |        0.6803 | 0.67x             |
| TensorRT FP16 (b1) |       1 |                    4.2  |           5.37 |           5.56 |              238.1 |             40.55 |                 1302 |        0.7038 |        0.6923 | 2.97x             |
| TensorRT INT8 (b1) |       1 |                    3.71 |           5.29 |           5.66 |              269.4 |             44.43 |                 1310 |        0.6861 |        0.6782 | 3.35x             |
| TensorRT FP16 (b8) |       8 |                    2.95 |           3.47 |           3.56 |              338.6 |             39.7  |                 1589 |        0.7038 |        0.6918 | 4.22x             |
