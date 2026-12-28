# Earlier model and HTTP experiments

These measurements predate the Kubernetes worker pool. Direct model throughput counts images per second. HTTP throughput counts completed requests per second.

## Step 5 - CPU Performance Benchmarking

In this step, I used the same/identical preprocessed inputs to benchmark PyTorch and ONNX Runtime, comparing batch sizes 1, 4, 8 and 32 (extreme case) using latency, throughput, and memory usage.

Each configuration used:

- 20 warmup iterations
- 300 measured inference iterations
- 3 independent benchmark trials
- Batch sizes 1, 4, 8, and 32
- Default CPU execution/threading settings for each runtime

Reported results are averages across the three trials. End-to-end API performance will be measured separately during load testing.

### Benchmark Results

| Runtime | Batch Size | Mean Latency (ms) | p95 (ms) | p99 (ms) | Throughput (images/s) |
|---|---:|---:|---:|---:|---:|
| PyTorch | 1 | 11.67 | 13.82 | 18.41 | 86.74 |
| PyTorch | 4 | 35.96 | 39.58 | 44.83 | 111.35 |
| PyTorch | 8 | 70.47 | 77.79 | 84.25 | **113.57** |
| PyTorch | 32 | 483.42 | 584.88 | 708.03 | 66.21 |
| ONNX Runtime | 1 | 13.66 | 14.81 | 16.87 | 74.17 |
| ONNX Runtime | 4 | 51.89 | 62.21 | 68.83 | 77.14 |
| ONNX Runtime | 8 | 99.70 | 103.56 | 111.02 | 80.25 |
| ONNX Runtime | 32 | **395.98** | **423.51** | **466.84** | **80.81** |

### Throughput Plot

![Throughput vs Batch Size](../benchmarks/plots/throughput_vs_batch.png)

### Latency Plot

![Latency vs Batch Size](../benchmarks/plots/latency_vs_batch.png)

### Process Memory Plot

![Process Memory vs Batch Size](../benchmarks/plots/memory_vs_batch.png)

### Key Findings

- PyTorch achieved the highest CPU throughput at batch size 8 (sweet spot),
  reaching 113.57 images/s across the repeated benchmark tests.

- When the batch size for PyTorch increased from 1 to 4 it substantially
  improved throughput, while increasing from 4 to 8 produced diminishing
  gains.

- At a batch size of 32, PyTorch throughput fell to 66.21 images/s,
  which indicated that the workload had moved beyond an efficient
  batching region on the tested hardware(CPU).

- ONNX Runtime throughput remained comparatively stable around
  74–81 images/s as the batch size increased.

- At a batch size of 32, ONNX Runtime outperformed PyTorch, achieving
  80.81 images/s compared to PyTorch's 66.21 images/s and reducing mean
  batch latency from 483.42 ms to 395.98 ms.

- These results demonstrate that inference runtime and batch-size
  selection are workload and hardware dependent rather than one
  runtime being universally faster.

The benchmark was repeated across three independent test suites to reduce the impact of transient system noise and background activity. Each runtime's default threading configuration was used rather than forcing identical thread counts.

The experiment was made to also measure inference execution independently from preprocessing and API serving overhead. These components will be evaluated separately during load testing.

Process memory measurements use resident set size (RSS), which represents the memory occupied by the Python process and runtime rather than exact model-only or peak tensor memory.

Performance can also vary with operating-system scheduling, background activity, power state, and thermal conditions, which is why each benchmark configuration was repeated across three independent test suites.

```text
Preprocessed ResNet18 Input
           ↓
        Runtime
    ┌──────┴──────┐
    ↓             ↓
 PyTorch      ONNX Runtime
    ↓             ↓
Batch Size: 1 / 4 / 8 / 32
    ↓             ↓
  Warmup Inference Runs
           ↓
  300 Measured Inference Runs
           ↓
 Collect Performance Metrics
           ↓
Mean / p50 / p95 / p99 Latency
Throughput / Process Memory
           ↓
Repeat Across 3 Test Suites
           ↓
Aggregate Results
           ↓
Compare Runtime & Batch Tradeoffs
           ↓
Generate Benchmark Plots
```
## Step 6 — Hardware-Aware Inference

After benchmarking PyTorch and ONNX Runtime on CPU, I investigated how the underlying hardware affected inference performance. But this time, I kept; the model, PyTorch runtime, input data, batch sizes, warmup count, and number of measured runs constant while changing only the execution device:

- CPU
- Apple MPS GPU acceleration

MPS operations were explicitly synchronized during benchmarking so that the measured latency represented completed accelerator execution rather than asynchronous command submission.

Each hardware configuration used:

- 20 warmup iterations
- 300 measured inference iterations
- 3 independent benchmark tests
- Batch sizes 1, 4, 8, and 32

### Hardware Benchmark Results

| Batch Size | CPU Mean (ms) | MPS Mean (ms) | CPU Throughput (img/s) | MPS Throughput (img/s) | MPS Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.66 | 3.32 | 93.81 | 301.63 | 3.21× |
| 4 | 35.36 | 9.12 | 113.12 | 438.89 | 3.88× |
| 8 | 74.08 | 16.84 | 109.06 | 475.28 | 4.40× |
| 32 | 466.00 | 64.05 | 68.67 | 499.59 | 7.28× |

### CPU vs MPS Throughput

![CPU vs MPS Throughput](../benchmarks/plots/cpu_vs_mps_throughput.png)

### CPU vs MPS Latency

![CPU vs MPS Latency](../benchmarks/plots/cpu_vs_mps_latency.png)

### Key Findings

- MPS(GPU) significantly outperformed CPU inference across every tested batch size.

- The MPS(GPU) speedup increased as the batch size grew, from about **3.2× at batch size 1** to about **7.3× at batch size 32**.

- CPU throughput improved initially, where it reached about **113 images/s at batch size 4**, before declining as larger batches pushed the workload beyond an efficient CPU operating region.

- MPS(GPU) scaled much better with increasing batch size, rising from about **302 images/s at batch size 1** to about **500 images/s at batch size 32**.

- MPS(GPU) also showed diminishing returns. Batch size 8 achieved about **475 images/s**, while batch size 32 achieved about **500 images/s**. The larger batch increased throughput by only about 5% while increasing mean batch latency from **16.84 ms to 64.05 ms**.

- For this workload, batch size 8 therefore provided a more balanced MPS(GPU) latency-throughput operating point than batch size 32.

- The widening CPU-to-MPS(GPU) speedup at large batches was caused by both stronger accelerator scaling and degrading CPU performance, rather than the accelerator alone becoming proportionally faster.

### Device Placement Overhead

The initial hardware benchmark measured device-resident inference which means both the model and input tensor were moved to MPS before timing started. To estimate the practical cost of accelerator device placement, I also compared device-resident inference with a second benchmark that moved the preprocessed CPU tensor to MPS(GPU) inside the timed region.

| Batch Size | MPS Inference Only | Transfer + Inference | Added Latency | Relative Overhead |
|---:|---:|---:|---:|---:|
| 1 | 3.30 ms | 3.49 ms | 0.19 ms | ~5.9% |
| 8 | 16.68 ms | 17.23 ms | 0.55 ms | ~3.3% |
| 32 | 64.85 ms | 65.77 ms | 0.92 ms | ~1.4% |

The absolute device-placement cost increased with batch size particularly because larger tensors were involved, but the placement cost represented a smaller percentage of total execution time as the workload grew. This demonstrated another form of amortization, where the accelerator setup and placement overhead becomes less significant relative to useful computation for larger workloads.

## Step 7 — End-to-End API Load Testing

After I benchmarked model execution directly, I evaluated how the FastAPI inference service behaved under concurrent request load. In this step, Locust was used to repeatedly send multipart image requests to the `/predict` endpoint using the same input image for every test.

The baseline serving configuration used:

- 1 Uvicorn worker
- PyTorch CPU inference
- ResNet18
- Same input image across all tests
- 30/60-second test duration
- Zero simulated user think time
- Concurrent user levels of 1, 5, 10, and 25

Unlike the model-only benchmarks, the measurements in this step include the complete request path:

- HTTP request handling
- Multipart file parsing
- Image decoding
- Preprocessing
- Model inference
- Postprocessing
- JSON serialization
- HTTP response delivery

### Load Test Results

| Concurrent Users | Avg Latency (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) | Failures |
|---:|---:|---:|---:|---:|---:|
| 1 | 16.19 | 19 | 26 | 61.65 | 0 |
| 5 | 73.73 | 78 | 89 | 67.59 | 0 |
| 10 | 152.83 | 180 | 240 | 65.23 | 0 |
| 25 | 368.88 | 380 | 420 | 67.50 | 0 |

### Throughput Under Load

![API Throughput vs Concurrent Users](../load_tests/plots/throughput_vs_users.png)

### Latency Under Load

![API Latency vs Concurrent Users](../load_tests/plots/latency_vs_users.png)

### Key Findings

- Throughput increased only by a bit from about 62 requests/sec at one user to about 68 requests/sec at five users.

- Increasing the concurrency beyond five users did not produce meaningful addition to the throughput. The service remained near approximately 65–68 requests/sec.

- Average latency increased substantially as the concurrency also increased:
  - 16.19 ms at 1 user
  - 73.73 ms at 5 users
  - 152.83 ms at 10 users
  - 368.88 ms at 25 users

- This indicates that the single-worker CPU serving configuration reached its effective capacity region quickly. Additional concurrency primarily increased waiting and queueing rather than completed request throughput.

- None of the requests failed during any of the tested concurrency levels, so overload manifested as increased latency rather than errors or crashes.

- These results demonstrate why model-only inference latency is not sufficient for evaluating a deployed ML service: client-visible performance depends on the complete request pipeline and behavior under concurrent load.
