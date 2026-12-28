# ML inference serving and performance regression testing

[![Inference CI](https://github.com/YawPremuh/ML-inference-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/YawPremuh/ML-inference-optimization/actions/workflows/ci.yml)

Serve ResNet-18 with PyTorch or ONNX Runtime, then measure how CPU limits, thread counts and concurrent requests affect throughput and tail latency. The repository includes a FastAPI service, a two-replica Kubernetes deployment, Prometheus and Grafana, and tools for comparing performance across revisions.

**Where does latency come from?** In a local kind experiment with eight concurrent clients, moving image processing and model execution off the event loop raised throughput from **28.86 to 43.12 requests/s** and lowered client P95 from **555 to 328 ms**. At 16 clients the trade-off reversed for latency. P95 rose from **803 to 1,201 ms**, and queueing accounted for **86.7%** of aggregate server time.

![Throughput and P95 latency by concurrent clients. Worker throughput peaks at eight clients and P95 increases sharply at sixteen.](docs/serving.png)

One sweep per implementation, 320 measured requests per point. [Results, limitations and recovery tests](docs/experiments.md) · [Measurement data](docs/results/serving.csv) · [Earlier CPU, MPS and Locust experiments](docs/early-benchmarks.md)

## Run a prediction

From the repository root with Docker running, build the CPU image. The build downloads pretrained weights, exports the ONNX model, then checks both runtimes with networking disabled.

```bash
docker build -t ml-inference:async-v1 .
docker run --rm -p 127.0.0.1:8000:8000 -e INFERENCE_RUNTIME=pytorch ml-inference:async-v1
```

In a second terminal, wait for readiness and submit the included test image.

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -i -F 'file=@images/dog2.jpg' http://127.0.0.1:8000/predict
```

The response includes the filename and three ranked classes. The expected first class is German shepherd. To use ONNX Runtime, restart the container with `INFERENCE_RUNTIME=onnx`. Both backends accept the same multipart request.

## Request path

```mermaid
flowchart TD
    A[Client] --> B[Kubernetes ClusterIP service]
    B --> C[FastAPI pod 1]
    B --> D[FastAPI pod 2]
    subgraph C1[Inside each pod]
        E[POST /predict] --> F{Capacity available?}
        F -->|No| G[HTTP 503 with Retry-After]
        F -->|Yes| H[Worker queue]
        H --> I[Decode and preprocess]
        I --> J[PyTorch or ONNX Runtime]
        J --> K[Top 3 predictions and Server-Timing]
    end
    C --> E
    D --> E
```

Each pod runs one Uvicorn process with its own model and executor. The application initializes and warms the runtime before serving traffic. After reading the upload it admits up to one running job and 16 waiting jobs per pod by default. This limit controls inference work, not upload size. Cancelling an HTTP task does not free a running worker prematurely.

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Classify an image uploaded as `file`. Invalid images return 400. |
| `GET /live` | Check whether the application can answer a liveness request. |
| `GET /ready` | Check runtime initialization and return the active backend. |
| `GET /health` | Basic service health. |
| `GET /metrics` | Scrape request counts, in-flight work, stage histograms and resource metrics. |

`Server-Timing` reports queue, decode, preprocess, inference, postprocess and total in milliseconds. Total ends when the response starts. Client timing also includes transport and reading the response. Kubernetes supplies `X-Pod-Name` for routing analysis.

## Deploy on local Kubernetes

Install kind and kubectl. The manifests use the default namespace and a locally loaded image with `imagePullPolicy: Never`. Skip cluster creation if `ml-inference` already exists. Build the image above before loading it.

```bash
kind create cluster --name ml-inference --wait 120s
kind load docker-image ml-inference:async-v1 --name ml-inference
kubectl --context kind-ml-inference -n default apply -f k8s/
kubectl --context kind-ml-inference -n default rollout status deployment/ml-inference --timeout=180s
kubectl --context kind-ml-inference -n default port-forward service/ml-inference 8081:80
```

Use port 8081 for a single-pod smoke test. The benchmark clients run inside the cluster and access the Service directly so both replicas can receive traffic.

| Deployment setting | Value | What it controls |
| --- | --- | --- |
| `INFERENCE_RUNTIME` | `pytorch` | Backend selected at startup |
| `WARMUP_STRATEGY` | `model` | Model warmup before readiness |
| `TORCH_INTRA_THREADS` | `4` | PyTorch intra-op parallelism for the serving comparison |
| `INFERENCE_WORKERS` | `1` | Concurrent pipeline executions per pod |
| `INFERENCE_QUEUE_SIZE` | `16` | Additional waiting jobs per pod |
| CPU / memory limit | 2 CPUs / 1 GiB | Per-replica resource ceiling |

The [deployment](k8s/deployment.yaml) uses a non-root user, startup, readiness and liveness probes, a five-second preStop delay and rolling updates with zero unavailable replicas. Four threads reproduce the architecture comparison. The separate thread sweep used an earlier serving path.

## Observe the service

The [Prometheus manifest](k8s/monitoring/prometheus.yaml) discovers individual pods and requests a 1 GiB persistent volume. The [Grafana manifest](k8s/monitoring/grafana.yaml) provisions its data source and dashboard. Create the admin secret once. Keep the generated password in a password manager and reuse the existing secret on subsequent deployments.

```bash
kubectl --context kind-ml-inference -n default apply -f k8s/monitoring/prometheus.yaml
# First install only. Save the printed password locally.
password="$(openssl rand -hex 24)"
printf '%s' "$password" | kubectl --context kind-ml-inference -n default create secret generic inference-grafana-admin --from-file=password=/dev/stdin
printf '%s\n' "$password"
unset password
kubectl --context kind-ml-inference -n default apply -f k8s/monitoring/grafana.yaml
kubectl --context kind-ml-inference -n default rollout status deployment/inference-grafana --timeout=180s
kubectl --context kind-ml-inference -n default port-forward service/inference-grafana 3000:3000
```

Open [ML Inference Operations](http://localhost:3000/d/ml-inference/ml-inference-operations) as `admin`. Run the concurrency smoke test below to populate prediction metrics. Compare per-pod throughput with latency, throttled CPU periods and memory usage. Counters reset on pod replacement. The resource collector requires Linux cgroup v2.

## Test and benchmark

Use Python 3.11 in a virtual environment. These commands install CPU dependencies, prepare the model and run the tests. Run the last command only after deploying to kind.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r requirements-ci.txt
python scripts/export_to_onnx.py
python -m pytest tests -q
python -m benchmarks.benchmark_concurrency --smoke
```

[Inference CI](.github/workflows/ci.yml) checks model export and correctness, saves JUnit results, builds the Docker image and tests both containers. Performance comparisons run separately on controlled hardware.

See the [experiment guide](docs/experiments.md) for the full concurrency sweep, recovery and rollout commands, regression thresholds and exit codes.
