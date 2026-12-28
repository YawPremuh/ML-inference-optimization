"""Closed-loop concurrency sweep on the current local kind deployment."""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from statistics import median
from benchmarks.benchmark_threads import CLIENT_SETUP, IMAGE, k, replicas, settings

CLIENT = CLIENT_SETUP + r'''
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

clients, count = map(int, sys.argv[2:4])
warm = [predict()[0] for _ in range(30)]
if set(warm) != set(pods):
    raise RuntimeError("Warmup missed a replica")
gate = Barrier(clients+1, timeout=20)
def worker(index):
    rows = []
    gate.wait()
    for i in range(index, count, clients):
        start = time.perf_counter()
        try:
            pod, ms = predict()
            rows.append(dict(id=i, pod=pod, ms=ms))
        except Exception as e:
            rows.append(dict(id=i, error=str(e), ms=(time.perf_counter()-start)*1000))
    return rows
with ThreadPoolExecutor(max_workers=clients) as pool:
    work = [pool.submit(worker, i) for i in range(clients)]
    before = snapshot()
    t = time.perf_counter()
    gate.wait()
    rows = [row for future in work for row in future.result()]
    elapsed = time.perf_counter()-t
after = snapshot()
print(json.dumps(dict(clients=clients, rows=rows, elapsed=elapsed, before=before, after=after)))
'''


def summarize(data, threads):
    ok = [r for r in data["rows"] if "error" not in r]
    times = sorted(r["ms"] for r in ok)
    totals = Counter()
    for pod, start in data["before"].items():
        end = data["after"][pod]
        for point in (start, end):
            if (point['ml_torch_threads{pool="intra"}'] != threads or
                    point["ml_cgroup_cpu_limit_cores"] != 2):
                raise RuntimeError("Unexpected thread count or quota")
        for key in ("cpu_periods", "cpu_throttled_periods", "cpu_seconds"):
            name = "ml_cgroup_" + key + "_total"
            delta = end[name] - start[name]
            if delta < 0:
                raise RuntimeError("Counter reset")
            totals[key] += delta
    def percentile(q):
        return round(times[math.ceil(q*len(times))-1], 2) if times else None
    return dict(clients=data["clients"], threads=threads, successes=len(ok),
                errors=len(data["rows"])-len(ok), pods=dict(Counter(r["pod"] for r in ok)),
                rps=round(len(ok)/data["elapsed"], 2),
                p50_ms=round(median(times), 2) if times else None,
                p95_ms=percentile(.95), p99_ms=percentile(.99),
                cores=round(totals["cpu_seconds"]/data["elapsed"], 2),
                throttled_pct=round(100*totals["cpu_throttled_periods"]/totals["cpu_periods"], 2)
                if totals["cpu_periods"] else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sweep(None, [2] if args.smoke else [1, 2, 4, 8, 16], 32 if args.smoke else 320)


def sweep(folder, levels, count=320):
    threads = int(settings() or 8)
    pods = replicas()
    client = "concurrency-" + str(time.time_ns())
    folder = folder or Path("benchmarks/reports/concurrency") / client
    folder.mkdir(parents=True)
    print(folder, flush=True)
    image = Path("images/dog2.jpg").read_bytes()
    k("run", client, "--image="+IMAGE, "--image-pull-policy=Never", "--restart=Never",
      '--overrides={"spec":{"automountServiceAccountToken":false,"activeDeadlineSeconds":1800}}',
      "--command", "--", "sleep", "1800")
    results = []
    try:
        k("wait", "--for=condition=Ready", "pod/"+client, "--timeout=60s")
        for n in levels:
            raw = k("exec", "-i", client, "--", "python", "-c", CLIENT,
                    json.dumps(pods), str(n), str(count), data=image)
            (folder / f"clients-{n}.json").write_text(raw)
            if replicas() != pods:
                raise RuntimeError("Replica change during test")
            result = summarize(json.loads(raw), threads)
            print(result, flush=True)
            results.append(result)
            (folder / "summary.json").write_text(json.dumps(results, indent=2))
            if result["errors"] or set(result["pods"]) != set(pods):
                raise SystemExit("Check failures or missing traffic before increasing load")
    finally:
        k("delete", "pod", client, "--wait=false", "--ignore-not-found")


if __name__ == "__main__":
    main()
