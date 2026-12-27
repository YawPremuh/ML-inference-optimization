"""Generate a local sequential HTTP baseline with alternating runtime order."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from benchmarks import benchmark_http as http


def summarize(rows):
    metrics = {}
    for row in rows:
        if len(row["samples_ms"]) != http.NUM_REQUESTS:
            raise ValueError("Incomplete trial")
        if row["server"] != rows[0]["server"]:
            raise ValueError("Server configuration changed during collection")
        metrics.setdefault("throughput_rps", []).append(row["throughput_rps"])
        for stage in ("total", "client", "inference"):
            for percentile in ("p50", "p95", "p99"):
                value = row["latency_ms"][stage][percentile]
                metrics.setdefault(f"{stage}_{percentile}_ms", []).append(value)
    for values in metrics.values():
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("Invalid measurement")
    return {key: {"median": median(v), "min": min(v), "max": max(v)}
            for key, v in metrics.items()}


def collect(rounds):
    client = http.client_info()
    if not client["git_commit"] or client["source_dirty"] is not False:
        raise ValueError("Commit benchmark, app and test changes before collecting")
    image = http.IMAGE_PATH.read_bytes()
    report = dict(schema_version=1, kind="http_baseline", client=client,
                  started_at_utc=datetime.now(timezone.utc).isoformat(),
                  workload=dict(image_sha256=hashlib.sha256(image).hexdigest(),
                                concurrency=1, measured_requests=http.NUM_REQUESTS,
                                warmup_requests=http.WARMUP_REQUESTS), rounds=rounds)
    trials = {name: [] for name in http.RUNTIMES}
    for index in range(rounds):
        print(f"Round {index+1}/{rounds}")
        order = list(trials)
        if index % 2:
            order.reverse()
        for name in order:
            result = http.benchmark(name, http.RUNTIMES[name], image)
            trials[name].append(result)
    if http.client_info() != client:
        raise ValueError("Client configuration or source changed")
    report["results"] = {name: dict(server=rows[0]["server"], metrics=summarize(rows),
                                    trials=rows) for name, rows in trials.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("Use an even number of rounds >= 2 for balanced ordering")
    if args.output.exists():
        parser.error("Choose a new output path")
    report = collect(args.rounds)
    payload = json.dumps(report, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        file.write(payload + "\n")
    print("Saved", args.output)
    for name, result in report["results"].items():
        print(name, "median [min, max]")
        for key, v in result["metrics"].items():
            print(f"{key}: {v['median']:.3f} [{v['min']:.3f}, {v['max']:.3f}]")


if __name__ == "__main__":
    main()
