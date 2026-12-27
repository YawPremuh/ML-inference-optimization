"""Run from project root via python -m benchmarks.benchmark_deployment."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
from time import monotonic, sleep
import requests
from benchmarks import benchmark_http as http
from benchmarks.baseline import summarize


def docker(*args):
    return sp.check_output(["docker", *args], text=True).strip()


@contextmanager
def serve(target, name, image):
    env = dict(INFERENCE_RUNTIME=name.lower(), WARMUP_STRATEGY="model", BENCHMARK_INFO="1")
    proc = cid = None
    try:
        if target == "docker":
            flags = [v for k, val in env.items() for v in ("-e", f"{k}={val}")]
            cid = docker("run", "-d", "-p", "127.0.0.1::8000", *flags, image)
            url = "http://" + docker("port", cid, "8000/tcp")
        else:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
                url = f"http://127.0.0.1:{port}"
                proc = sp.Popen([sys.executable, "-m", "uvicorn", "app.main:app",
                                 "--fd", str(sock.fileno()), "--workers", "1", "--no-access-log"],
                                env={**os.environ, **env}, pass_fds=(sock.fileno(),))
        deadline = monotonic() + 90
        while monotonic() < deadline:
            if proc and proc.poll() is not None:
                raise RuntimeError("Native service exited during startup")
            try:
                if requests.get(url + "/ready", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            sleep(.25)
        else:
            raise TimeoutError(f"{target} {name} failed readiness")
        yield url
    except Exception:
        if cid:
            sp.run(["docker", "logs", "--tail", "20", cid])
        raise
    finally:
        if cid:
            docker("rm", "-f", cid)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="ml-inference:dual-runtime")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    image = docker("image", "inspect", "--format", "{{.Id}}", args.image)
    data = http.IMAGE_PATH.read_bytes()
    client = http.client_info()
    if client["source_dirty"] is not False:
        parser.error("Commit source edits before benchmarking")
    args.output.mkdir(parents=True, exist_ok=False)
    groups = {(name, target): [] for name in http.RUNTIMES for target in ("native", "docker")}
    # Each backend runs three times in each environment order.
    for i in range(6):
        for name, target in (list(groups) if i % 2 == 0 else reversed(groups)):
            print(f"Round {i+1}/6 {target} {name}", flush=True)
            with serve(target, name, image) as url:
                result = http.benchmark(name, url, data)
            groups[name, target].append(result)
            path = args.output / f"{i+1}-{name}-{target}.json"
            path.write_text(json.dumps(result, allow_nan=False))
    if client != http.client_info():
        raise RuntimeError("Source changed during benchmark")
    summary = {"client": client, "image_id": image, "image_sha256": hashlib.sha256(data).hexdigest(),
               "warmups": http.WARMUP_REQUESTS, "requests": http.NUM_REQUESTS,
               "rounds": 6, "concurrency": 1, "results": {}}
    for name in http.RUNTIMES:
        results = summary["results"][name] = {}
        for target in ("native", "docker"):
            rows = groups[name, target]
            results[target] = dict(server=rows[0]["server"], metrics=summarize(rows))
        print(f"\n{name:20}  Native    Docker    Change")
        for key in ("throughput_rps", "total_p50_ms", "total_p95_ms", "client_p95_ms", "inference_p50_ms"):
            a, b = [results[t]["metrics"][key]["median"] for t in ("native", "docker")]
            print(f"{key:20} {a:8.3f} {b:9.3f} {b/a-1:+9.2%}")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
