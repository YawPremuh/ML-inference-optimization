# Inference performance comparison

**PASS** — 0 of 4 checks failed.

Values are medians across 6 rounds. Latency is in ms and throughput is in requests/s.

After omitting one round, the overall verdict changed in 0 of 12 checks. The table shows the full sample.

## Policy checks

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | throughput_rps | 59.060 | 65.674 | +11.20% | 10% drop | PASS |
| PyTorch | total_p95_ms | 19.727 | 17.005 | -13.80% | 15% rise | PASS |
| ONNX | throughput_rps | 58.755 | 60.014 | +2.14% | 10% drop | PASS |
| ONNX | total_p95_ms | 20.510 | 18.012 | -12.18% | 15% rise | PASS |

## Other metrics

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | total_p50_ms | 14.449 | 13.735 | -4.94% | — | INFO |
| PyTorch | total_p99_ms | 33.891 | 22.716 | -32.97% | — | INFO |
| PyTorch | client_p50_ms | 15.375 | 14.548 | -5.38% | — | INFO |
| PyTorch | client_p95_ms | 20.806 | 18.009 | -13.44% | — | INFO |
| PyTorch | client_p99_ms | 36.369 | 23.871 | -34.36% | — | INFO |
| PyTorch | inference_p50_ms | 11.676 | 11.071 | -5.19% | — | INFO |
| PyTorch | inference_p95_ms | 16.644 | 14.058 | -15.54% | — | INFO |
| PyTorch | inference_p99_ms | 29.490 | 18.101 | -38.62% | — | INFO |
| ONNX | total_p50_ms | 15.393 | 15.262 | -0.85% | — | INFO |
| ONNX | total_p99_ms | 24.158 | 19.681 | -18.53% | — | INFO |
| ONNX | client_p50_ms | 16.144 | 16.014 | -0.80% | — | INFO |
| ONNX | client_p95_ms | 21.784 | 19.011 | -12.73% | — | INFO |
| ONNX | client_p99_ms | 25.671 | 20.710 | -19.32% | — | INFO |
| ONNX | inference_p50_ms | 12.648 | 12.606 | -0.33% | — | INFO |
| ONNX | inference_p95_ms | 16.549 | 15.049 | -9.06% | — | INFO |
| ONNX | inference_p99_ms | 19.286 | 16.631 | -13.76% | — | INFO |
