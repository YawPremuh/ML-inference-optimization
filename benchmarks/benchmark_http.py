import platform
import subprocess
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import numpy as np
import requests


IMAGE_PATH = Path("images/dog2.jpg")

WARMUP_REQUESTS = 10
NUM_REQUESTS = 100

RUNTIMES = {
    "PyTorch": "http://127.0.0.1:8000",
    "ONNX": "http://127.0.0.1:8001"
}


def parse_server_timing(header):
    """Extract latency measurements from Server-Timing."""

    timings = {}

    for item in header.split(","):
        name, duration = item.strip().split(";dur=")
        timings[name] = float(duration)

    return timings


def send_request(session, url, image_bytes):
    """Send one prediction request and collect timings."""

    files = {
        "file": (
            IMAGE_PATH.name,
            image_bytes,
            "image/jpeg"
        )
    }

    start = perf_counter()

    response = session.post(
        f"{url}/predict",
        files=files,
        timeout=30
    )

    client_ms = (perf_counter() - start) * 1000

    response.raise_for_status()

    timings = parse_server_timing(
        response.headers["Server-Timing"]
    )

    timings["client"] = client_ms

    # Calculate uninstrumented server overhead
    measured = (
        timings.get("queue", 0.0)
        + timings["decode"]
        + timings["preprocess"]
        + timings["inference"]
        + timings["postprocess"]
    )

    timings["overhead"] = timings["total"] - measured

    # Validate prediction correctness
    prediction = response.json()["predictions"][0]

    if prediction["Class"] != "German shepherd":
        raise ValueError("Unexpected prediction")

    return timings


def benchmark(name, url, image_bytes):
    """Benchmark a running inference service."""

    print(f"\\n===== {name} =====".replace("\\n", "\n"))

    measurements = []

    with requests.Session() as session:

        # Verify runtime identity
        response = session.get(f"{url}/ready", timeout=10)

        response.raise_for_status()

        runtime = response.json()["runtime"]

        expected = {
            "PyTorch": "PyTorchRuntime",
            "ONNX": "ONNXRuntime"
        }

        if runtime != expected[name]:
            raise ValueError(f"Unexpected runtime: {runtime}")

        response = session.get(f"{url}/benchmark-info", timeout=10)
        if response.status_code == 404:
            raise RuntimeError("Restart both servers with BENCHMARK_INFO=1")
        response.raise_for_status()
        server = response.json()
        if server["runtime"] != runtime:
            raise ValueError("Server metadata does not match readiness")
        print(f"Runtime: {runtime}")

        # Warmup phase
        print(f"Warmup requests: {WARMUP_REQUESTS}")

        for _ in range(WARMUP_REQUESTS):
            send_request(session, url, image_bytes)

        # Measurement phase
        print(f"Measured requests: {NUM_REQUESTS}")

        start = perf_counter()

        for _ in range(NUM_REQUESTS):
            timings = send_request(
                session,
                url,
                image_bytes
            )

            measurements.append(timings)

        elapsed = perf_counter() - start

    throughput = NUM_REQUESTS / elapsed

    # Calculate latency percentiles
    print()
    print(
        f"{'Stage':<16}"
        f"{'P50':>12}"
        f"{'P95':>12}"
        f"{'P99':>12}"
    )

    print("-" * 52)

    stages = [
        "decode",
        "preprocess",
        "inference",
        "postprocess",
        "overhead",
        "total",
        "client"
    ]

    if all("queue" in row for row in measurements):
        stages.insert(0, "queue")

    latency = {}
    for stage in stages:

        values = [
            measurement[stage]
            for measurement in measurements
        ]

        p50, p95, p99 = np.percentile(
            values, [50, 95, 99]
        )

        latency[stage] = {
            "p50": float(p50), "p95": float(p95), "p99": float(p99)
        }
        print(
            f"{stage:<16}"
            f"{p50:>12.3f}"
            f"{p95:>12.3f}"
            f"{p99:>12.3f}"
        )

    print("-" * 52)

    print(f"Throughput: {throughput:.2f} requests/sec")

    inference_share = (
        sum(m["inference"] for m in measurements)
        / sum(m["total"] for m in measurements)
    ) * 100

    print(f"Inference share: {inference_share:.2f}%")

    return {
        "runtime": runtime,
        "server": server,
        "latency_ms": latency,
        "throughput_rps": throughput,
        "inference_share_pct": inference_share,
        "samples_ms": measurements,
    }


def client_info():
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, timeout=3, stderr=subprocess.DEVNULL
        ).strip()
    try:
        revision = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--", "app", "benchmarks/*.py", "tests"))
    except (OSError, subprocess.SubprocessError):
        revision = dirty = None
    return {"git_commit": revision, "source_dirty": dirty,
            "python": platform.python_version(), "numpy": np.__version__,
            "requests": requests.__version__}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark local inference services")
    parser.add_argument("--output", type=Path, help="New JSON report path")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error(f"Report already exists: {args.output}")

    image_bytes = IMAGE_PATH.read_bytes()
    report = {
        "schema_version": 2,
        "client": client_info(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "workload": {
            "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
            "warmup_requests": WARMUP_REQUESTS,
            "measured_requests": NUM_REQUESTS,
            "concurrency": 1,
        },
        "results": {},
    }
    for name, url in RUNTIMES.items():
        report["results"][name] = benchmark(name, url, image_bytes)

    if args.output:
        payload = json.dumps(report, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
