# Inference performance comparison

**INCONCLUSIVE** — 2 of 4 checks failed.

Values are medians across 6 rounds. Latency is in ms and throughput is in requests/s.

After omitting one round, the overall verdict changed in 5 of 12 checks. The table shows the full sample.

Collect fresh reference and candidate runs before deciding.

## Policy checks

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | throughput_rps | 65.674 | 59.060 | -10.07% | 10% drop | FAIL |
| PyTorch | total_p95_ms | 17.005 | 19.727 | +16.01% | 15% rise | FAIL |
| ONNX | throughput_rps | 60.014 | 58.755 | -2.10% | 10% drop | PASS |
| ONNX | total_p95_ms | 18.012 | 20.510 | +13.87% | 15% rise | PASS |

## Other metrics

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | total_p50_ms | 13.735 | 14.449 | +5.20% | — | INFO |
| PyTorch | total_p99_ms | 22.716 | 33.891 | +49.19% | — | INFO |
| PyTorch | client_p50_ms | 14.548 | 15.375 | +5.68% | — | INFO |
| PyTorch | client_p95_ms | 18.009 | 20.806 | +15.53% | — | INFO |
| PyTorch | client_p99_ms | 23.871 | 36.369 | +52.35% | — | INFO |
| PyTorch | inference_p50_ms | 11.071 | 11.676 | +5.47% | — | INFO |
| PyTorch | inference_p95_ms | 14.058 | 16.644 | +18.40% | — | INFO |
| PyTorch | inference_p99_ms | 18.101 | 29.490 | +62.92% | — | INFO |
| ONNX | total_p50_ms | 15.262 | 15.393 | +0.86% | — | INFO |
| ONNX | total_p99_ms | 19.681 | 24.158 | +22.75% | — | INFO |
| ONNX | client_p50_ms | 16.014 | 16.144 | +0.81% | — | INFO |
| ONNX | client_p95_ms | 19.011 | 21.784 | +14.59% | — | INFO |
| ONNX | client_p99_ms | 20.710 | 25.671 | +23.95% | — | INFO |
| ONNX | inference_p50_ms | 12.606 | 12.648 | +0.33% | — | INFO |
| ONNX | inference_p95_ms | 15.049 | 16.549 | +9.97% | — | INFO |
| ONNX | inference_p99_ms | 16.631 | 19.286 | +15.96% | — | INFO |
