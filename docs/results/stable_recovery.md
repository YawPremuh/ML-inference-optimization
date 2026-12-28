# Inference performance comparison

**PASS** — 0 of 4 checks failed.

Values are medians across 6 rounds. Latency is in ms and throughput is in requests/s.

After omitting one round, the overall verdict changed in 0 of 12 checks. The table shows the full sample.

## Policy checks

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | throughput_rps | 60.606 | 65.481 | +8.04% | 10% drop | PASS |
| PyTorch | total_p95_ms | 18.725 | 15.636 | -16.50% | 15% rise | PASS |
| ONNX | throughput_rps | 54.792 | 58.383 | +6.55% | 10% drop | PASS |
| ONNX | total_p95_ms | 20.483 | 17.674 | -13.71% | 15% rise | PASS |

## Other metrics

| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |
|---|---|---:|---:|---:|---:|---|
| PyTorch | total_p50_ms | 14.788 | 14.222 | -3.83% | — | INFO |
| PyTorch | total_p99_ms | 29.824 | 16.576 | -44.42% | — | INFO |
| PyTorch | client_p50_ms | 15.675 | 15.066 | -3.88% | — | INFO |
| PyTorch | client_p95_ms | 19.770 | 16.584 | -16.12% | — | INFO |
| PyTorch | client_p99_ms | 33.491 | 17.512 | -47.71% | — | INFO |
| PyTorch | inference_p50_ms | 11.987 | 11.462 | -4.38% | — | INFO |
| PyTorch | inference_p95_ms | 15.392 | 12.829 | -16.65% | — | INFO |
| PyTorch | inference_p99_ms | 24.818 | 13.620 | -45.12% | — | INFO |
| ONNX | total_p50_ms | 15.548 | 16.082 | +3.44% | — | INFO |
| ONNX | total_p99_ms | 30.236 | 22.036 | -27.12% | — | INFO |
| ONNX | client_p50_ms | 16.405 | 16.930 | +3.20% | — | INFO |
| ONNX | client_p95_ms | 21.650 | 18.815 | -13.09% | — | INFO |
| ONNX | client_p99_ms | 33.043 | 23.087 | -30.13% | — | INFO |
| ONNX | inference_p50_ms | 12.726 | 13.124 | +3.13% | — | INFO |
| ONNX | inference_p95_ms | 16.430 | 14.589 | -11.21% | — | INFO |
| ONNX | inference_p99_ms | 23.151 | 16.665 | -28.02% | — | INFO |
