"""Run from project root on macOS/Linux. One fresh Uvicorn worker per trial."""
import argparse
import csv
import os
from pathlib import Path
import random
import socket
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

import requests
from benchmark_http import IMAGE_PATH, send_request


def trial(runtime, strategy, data):
    env = dict(os.environ, INFERENCE_RUNTIME=runtime, WARMUP_STRATEGY=strategy)
    with socket.socket() as sock, requests.Session() as session:
        session.trust_env = False
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        start = perf_counter()
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--fd",
             str(sock.fileno()), "--workers", "1", "--log-level", "warning",
             "--no-access-log"], env=env, pass_fds=(sock.fileno(),))
        try:
            while True:
                if proc.poll() is not None or perf_counter() - start > 60:
                    raise RuntimeError(f"Startup failed: {runtime}/{strategy}")
                try:
                    ready = session.get(url + "/ready", timeout=1)
                    ready.raise_for_status()
                    break
                except requests.ConnectionError:
                    sleep(.025)
            ready_ms = (perf_counter() - start) * 1000
            expected = {"pytorch": "PyTorchRuntime", "onnx": "ONNXRuntime"}
            if ready.json()["runtime"] != expected[runtime]:
                raise RuntimeError("Wrong backend")
            first = send_request(session, url, data)
            elapsed = (perf_counter() - start) * 1000
            warm = [send_request(session, url, data)["total"] for _ in range(15)]
            return dict(ready_ms=ready_ms, launch_to_prediction_ms=elapsed,
                        warm_median_ms=median(warm[5:]),
                        **{f"first_{k}_ms": v for k, v in first.items()})
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("startup.csv"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use at least one round")
    data = IMAGE_PATH.read_bytes()
    rng = random.Random(42)
    groups = {(r, s): [] for r in ("pytorch", "onnx") for s in ("model", "pipeline")}
    with args.output.open("x", newline="") as file:
        writer = None
        for i in range(args.rounds):
            order = list(groups)
            rng.shuffle(order)
            for runtime, strategy in order:
                print(f"Round {i+1}: {runtime} {strategy}", flush=True)
                row = dict(round=i+1, runtime=runtime, strategy=strategy,
                           **trial(runtime, strategy, data))
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                groups[runtime, strategy].append(row)
    print("Medians (ms): runtime strategy ready first_server launch_to_prediction warm")
    for key, rows in groups.items():
        fields = ("ready_ms", "first_total_ms", "launch_to_prediction_ms", "warm_median_ms")
        print(*key, *(f"{median(row[k] for row in rows):.2f}" for k in fields))


if __name__ == "__main__":
    main()
