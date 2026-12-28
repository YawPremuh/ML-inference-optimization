# Inference performance comparison

**REGRESSION** — 1 of 4 checks failed.

Values are medians across 6 rounds. Latency is in ms and throughput is in requests/s.

After omitting one round, the overall verdict changed in 0 of 12 checks. The table shows the full sample.

## Policy checks

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | throughput_rps | 60.606 | 47.566 | -21.52% | 10% drop | FAIL |
| PyTorch | total_p95_ms | 18.725 | 21.465 | +14.63% | 15% rise | PASS |
| ONNX | throughput_rps | 54.792 | 60.985 | +11.30% | 10% drop | PASS |
| ONNX | total_p95_ms | 20.483 | 16.834 | -17.81% | 15% rise | PASS |

## Other metrics

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | total_p50_ms | 14.788 | 20.063 | +35.67% | — | INFO |
| PyTorch | total_p99_ms | 29.824 | 22.057 | -26.04% | — | INFO |
| PyTorch | client_p50_ms | 15.675 | 20.876 | +33.18% | — | INFO |
| PyTorch | client_p95_ms | 19.770 | 22.317 | +12.88% | — | INFO |
| PyTorch | client_p99_ms | 33.491 | 22.919 | -31.57% | — | INFO |
| PyTorch | inference_p50_ms | 11.987 | 17.395 | +45.12% | — | INFO |
| PyTorch | inference_p95_ms | 15.392 | 18.712 | +21.57% | — | INFO |
| PyTorch | inference_p99_ms | 24.818 | 19.397 | -21.84% | — | INFO |
| ONNX | total_p50_ms | 15.548 | 15.249 | -1.92% | — | INFO |
| ONNX | total_p99_ms | 30.236 | 19.817 | -34.46% | — | INFO |
| ONNX | client_p50_ms | 16.405 | 15.975 | -2.62% | — | INFO |
| ONNX | client_p95_ms | 21.650 | 17.694 | -18.27% | — | INFO |
| ONNX | client_p99_ms | 33.043 | 20.776 | -37.12% | — | INFO |
| ONNX | inference_p50_ms | 12.726 | 12.556 | -1.33% | — | INFO |
| ONNX | inference_p95_ms | 16.430 | 13.696 | -16.64% | — | INFO |
| ONNX | inference_p99_ms | 23.151 | 15.628 | -32.49% | — | INFO |
