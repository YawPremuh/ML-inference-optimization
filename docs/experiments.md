# Reproducing the performance experiments

Start from the [setup guide](../README.md). Run commands from the repository root. The Kubernetes clients target the `kind-ml-inference` context and `default` namespace. The experiments below used one local ARM64 kind node on Docker Desktop and the same JPEG for every request. Different hardware, image sizes, background activity or arrival patterns can change the results.

## Where the worker pool helps

The control executed the synchronous pipeline inside an async handler. The candidate moved decoding, preprocessing, inference and postprocessing onto a dedicated worker. Both served ResNet-18 on two PyTorch replicas with four intra-op threads and two CPUs per replica. Each client sent its next request after the previous one finished. Each load level used 30 warmups followed by 320 measured requests with a five-second HTTP socket timeout.

| Clients | Control req/s | Worker req/s | Control P95 ms | Worker P95 ms | Worker queue P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.72 | 30.17 | 89.94 | 58.53 | 0.08 |
| 2 | 25.82 | 38.87 | 131.77 | 87.67 | 48.37 |
| 4 | 28.82 | 41.44 | 247.53 | 168.15 | 123.18 |
| 8 | 28.86 | 43.12 | 554.62 | 327.51 | 288.18 |
| 16 | 32.53 | 35.42 | 802.91 | 1200.52 | 950.54 |

All 3,200 measured requests returned the expected top class. P95 uses nearest rank over successful requests. Queue share divides the sum of wait times by the sum of server totals. Stage percentiles cannot be added to obtain total P95. The control has no queue instrumentation, so its corresponding [CSV fields](results/serving.csv) are blank.

Eight clients gave the highest worker throughput in this sweep. At 16, the worker's P99 reached 2,159 ms versus 961 ms for the control. The comparison used one sweep per image, run sequentially. It cannot establish statistical significance or attribute every change to the executor. Neither sweep recorded new probe failures, so probe latency improvement remains unmeasured.

```bash
python -m benchmarks.benchmark_concurrency --image ml-inference:async-v1
```

The client writes raw timings and a summary under `benchmarks/reports/concurrency/`. It stops on errors or missing replica traffic. To reproduce the control, build the earlier code in a separate worktree. These commands temporarily change the deployment. Restore the candidate even if the control fails.

```bash
git worktree add --detach ../inference-control bf3663b
docker build -t ml-inference:threads-v1 ../inference-control
kind load docker-image ml-inference:threads-v1 --name ml-inference
(
  set -e
  deploy() {
    kubectl --context kind-ml-inference -n default set image deployment/ml-inference inference="ml-inference:$1"
    kubectl --context kind-ml-inference -n default rollout status deployment/ml-inference --timeout=180s
  }
  trap 'deploy async-v1' EXIT
  deploy threads-v1
  python -m benchmarks.benchmark_concurrency --image ml-inference:threads-v1
)
```

Regenerate the README figure from the committed data with `python -m pip install matplotlib` and `python docs/plot_serving.py`.

## CPU thread sweep

The [thread experiment](results/threads.csv) ran on the earlier `threads-v1` image. At 16 clients, the medians of the first three complete rounds were:

| PyTorch intra-op threads | Requests/s | Client P95 ms | Client P99 ms |
| ---: | ---: | ---: | ---: |
| 8 | 22.09 | 1192.20 | 1306.07 |
| 1 | 36.55 | 752.17 | 815.17 |

One thread increased throughput by 65.5% and lowered P99 by 37.6% in this comparison. The first three rounds covered 19,200 successful requests. Round four stopped at four threads and 16 clients when 11 of 320 requests timed out. The CSV retains that partial round. The cause remains unresolved. The thread result does not establish the optimal setting for the worker pool.

To repeat, install matplotlib and run `python -m benchmarks.validate_concurrency --run` **inside the control deployment window** in place of the single control sweep. This changes thread counts, rolls pods and attempts to restore the starting override. Expect four rounds of five concurrency levels at four thread settings if every trial succeeds.

## Recovery and rolling updates

With two replicas and a five-second preStop delay, five [graceful deletion trials](results/recovery.csv) recorded 952 successes across 952 requests. Median time to observe two ready endpoints was 4.13 s. The first verified replacement response arrived after a median of 4.27 s. A prior trial without the delay recorded three failures in 218 requests. These are local graceful deletions on one node. Abrupt process loss, node failure and network partitions were not tested.

A separate PyTorch to ONNX rollout and rollback returned the expected three classes for 250 of 250 requests. Client P95 rose from 169 ms at baseline to 391 ms during rollout. Some responses crossed phase boundaries, so phase labels alone do not prove backend identity. Both reliability experiments predate the worker pool.

```bash
python benchmarks/benchmark_routing.py
python benchmarks/benchmark_recovery.py
python benchmarks/benchmark_rollout.py
```

Recovery defaults to read-only preflight. Rollout defaults to a traffic smoke test. Add `--run` to recovery to delete one inference pod or to rollout to change the serving runtime and roll back. Use a disposable cluster.

## Regression checks

Start the two local servers in separate terminals with the virtual environment active and the ONNX model exported. Choose free ports 8000 and 8001 by stopping any previous servers on those ports first.

```bash
INFERENCE_RUNTIME=pytorch BENCHMARK_INFO=1 python -m uvicorn app.main:app --port 8000 --no-access-log
```

```bash
INFERENCE_RUNTIME=onnx BENCHMARK_INFO=1 python -m uvicorn app.main:app --port 8001 --no-access-log
```

Use a clean checkout. Capture a reference, then repeat after restarting both servers on the candidate revision under matching conditions. Use new output paths for every experiment.

```bash
python -m benchmarks.baseline --rounds 6 --output benchmarks/reports/reference.json
python -m benchmarks.baseline --rounds 6 --output benchmarks/reports/candidate.json
python -m benchmarks.compare benchmarks/reports/reference.json benchmarks/reports/candidate.json --check-stability --report-dir benchmarks/reports/comparison
```

The [policy](../benchmarks/thresholds.json) permits up to a 10% throughput drop and 15% increase in total server P95. Other percentiles are diagnostic. The stability check omits one round at a time from either report. Its overlapping checks measure sensitivity, not a failure probability.

| Example | Verdict | Exit code |
| --- | --- | ---: |
| [Unmodified control](results/stable_control.md) | PASS | 0 |
| [Injected 5 ms PyTorch delay](results/stable_regression.md) | REGRESSION | 1 |
| Invalid input or existing report directory | Argument error | 2 |
| [Reversed control, 5 of 12 verdicts changed](results/stable_reverse.md) | INCONCLUSIVE | 3 |
| [Delay removed](results/stable_recovery.md) | PASS | 0 |
