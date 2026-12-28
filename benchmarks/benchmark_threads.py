"""Run from repo root. Default verifies settings. --run changes and restores local kind."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import time

K = ["kubectl", "--context", "kind-ml-inference", "-n", "default"]
DEPLOY = "deployment/ml-inference"
IMAGE = "ml-inference:threads-v1"
KEY = "TORCH_INTRA_THREADS"
# Each setting occupies each position once over four rounds.
ORDER = [(0, 1, 4, 2), (1, 2, 0, 4), (2, 4, 1, 0), (4, 0, 2, 1)]

CLIENT_SETUP = r'''
import http.client, json, sys, time
pods = json.loads(sys.argv[1])
body = (b'--sample\r\nContent-Disposition: form-data; name="file"; filename="dog2.jpg"\r\n'
        b'Content-Type: image/jpeg\r\n\r\n' + sys.stdin.buffer.read() + b'\r\n--sample--\r\n')

def snapshot():
    result = {}
    for name, ip in pods.items():
        conn = http.client.HTTPConnection(ip, 8000, timeout=5)
        conn.request("GET", "/metrics")
        lines = conn.getresponse().read().decode().splitlines()
        conn.close()
        result[name] = {line.split()[0]: float(line.split()[1]) for line in lines
                        if line.startswith(("ml_cgroup_", "ml_torch_threads"))}
    return result

def predict(with_timing=False):
    c = http.client.HTTPConnection("ml-inference", 80, timeout=5)
    t = time.perf_counter()
    try:
        c.request("POST", "/predict", body, {"Content-Type":"multipart/form-data; boundary=sample",
                                            "Connection":"close"})
        r = c.getresponse()
        data = r.read()
        ms = (time.perf_counter()-t)*1000
        pod = r.getheader("X-Pod-Name")
        if r.status != 200 or pod not in pods or json.loads(data)["predictions"][0]["Class"]!="German shepherd":
            raise ValueError((r.status,pod))
        if with_timing:
            return pod, ms, r.getheader("Server-Timing", "")
        return [pod,ms]
    finally:
        c.close()

'''

CLIENT = CLIENT_SETUP + r'''
warm = [predict()[0] for _ in range(30)]
if set(warm)!=set(pods):
    raise RuntimeError("Warmup missed a replica")
before = snapshot()
t = time.perf_counter()
samples, errors = [], []
for i in range(200):
    try:
        samples.append(predict())
    except Exception as e:
        errors.append([i,str(e)])
elapsed = time.perf_counter()-t
print(json.dumps(dict(samples=samples,errors=errors,elapsed=elapsed,before=before,after=snapshot())))
'''


def k(*args, data=None):
    return subprocess.check_output(K + list(args), input=data, timeout=240).decode().strip()


def settings(expected_image=IMAGE):
    d = json.loads(k("get", DEPLOY, "-o", "json"))
    c = d["spec"]["template"]["spec"]["containers"][0]
    env = {e["name"]: e.get("value", "") for e in c["env"]}
    if (d["spec"]["replicas"] != 2 or c["image"] != expected_image or
            env.get("INFERENCE_RUNTIME") != "pytorch" or env.get("WARMUP_STRATEGY") != "model"):
        raise RuntimeError(f"Expected two {expected_image} PyTorch replicas with model warmup")
    if expected_image == "ml-inference:async-v1" and (
        env.get("INFERENCE_WORKERS", "1") != "1" or
        env.get("INFERENCE_QUEUE_SIZE", "16") != "16" or env.get(KEY) != "4"
    ):
        raise RuntimeError("Expected 4 intra-op threads, 1 worker and 16 queue slots")
    return env.get(KEY)


def replicas():
    pods = json.loads(k("get", "pods", "-l", "app=ml-inference", "-o", "json"))["items"]
    ready = {p["metadata"]["name"]: p["status"]["podIP"] for p in pods
             if not p["metadata"].get("deletionTimestamp") and
             any(c["type"] == "Ready" and c["status"] == "True" for c in p["status"].get("conditions", []))}
    if len(ready) != 2:
        raise RuntimeError("Expected two ready pods")
    return ready


def change(value):
    k("set", "env", DEPLOY, KEY + ("=" + str(value) if value else "-"))
    k("rollout", "status", DEPLOY, "--timeout=180s")
    time.sleep(6)


def summarize(row, expected, inter):
    if row["errors"] or len(row["samples"]) != 200:
        raise RuntimeError("Invalid trial: inspect raw failures")
    times = sorted(ms for _, ms in row["samples"])
    if {name for name, _ in row["samples"]} != set(row["before"]):
        raise RuntimeError("Missing replica")
    periods = throttled = cpu = 0
    for pod, a in row["before"].items():
        b = row["after"][pod]
        for values in (a, b):
            if (values['ml_torch_threads{pool="intra"}'] != expected or
                    values['ml_torch_threads{pool="inter"}'] != inter or
                    values["ml_cgroup_cpu_limit_cores"] != 2):
                raise RuntimeError("Thread or CPU configuration mismatch")
        def delta(metric):
            key = "ml_cgroup_" + metric + "_total"
            if b[key] < a[key]:
                raise RuntimeError("Counter reset")
            return b[key] - a[key]
        periods += delta("cpu_periods")
        throttled += delta("cpu_throttled_periods")
        cpu += delta("cpu_seconds")
    return dict(rps=len(times)/row["elapsed"], p50_ms=median(times),
                p95_ms=times[189], p99_ms=times[197], cores=cpu/row["elapsed"],
                throttled_pct=100*throttled/periods,
                end_mib_per_pod=median(x["ml_cgroup_memory_bytes"] for x in row["after"].values())/2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if settings() is not None:
        raise SystemExit("Start with TORCH_INTRA_THREADS unset")
    k("rollout", "status", DEPLOY, "--timeout=180s")
    pools = []
    for pod in replicas():
        text = k("exec", pod, "--", "python", "-c",
                 'import urllib.request as u;print(u.urlopen("http://localhost:8000/metrics",timeout=5).read().decode())')
        pool = {s.split()[0]: int(float(s.split()[1])) for s in text.splitlines() if s.startswith("ml_torch_threads{")}
        print(pod, pool)
        pools.append(pool)
    default = pools[0]['ml_torch_threads{pool="intra"}']
    inter = pools[0]['ml_torch_threads{pool="inter"}']
    if pools[0] != pools[1]:
        raise SystemExit("Inconsistent settings")
    if not args.run:
        return
    image = Path("images/dog2.jpg").read_bytes()
    client = "threads-client-" + str(time.time_ns())
    folder = Path("benchmarks/reports/threads") / client
    folder.mkdir(parents=True)
    print(folder, flush=True)
    results = {n: [] for n in ORDER[0]}
    k("run", client, "--image="+IMAGE, "--image-pull-policy=Never", "--restart=Never",
      '--overrides={"spec":{"automountServiceAccountToken":false,"activeDeadlineSeconds":3600}}',
      "--command", "--", "sleep", "3600")
    try:
        k("wait", "--for=condition=Ready", "pod/"+client, "--timeout=60s")
        for i, order in enumerate(ORDER, 1):
            for n in order:
                label = n or "default"
                print("Round", i, "intra", label, flush=True)
                if settings() != (str(n) if n else None):
                    change(n)
                pods = replicas()
                raw = k("exec", "-i", client, "--", "python", "-c", CLIENT, json.dumps(pods), data=image)
                (folder / f"{i}-{label}.json").write_text(raw)
                stats = summarize(json.loads(raw), n or default, inter)
                results[n].append(stats)
                print({key: round(value, 3) for key,value in stats.items()}, flush=True)
    finally:
        try:
            if settings() is not None:
                change(0)
        finally:
            k("delete", "pod", client, "--wait=false", "--ignore-not-found")
    summary = {str(n or "default"): {key: round(median(t[key] for t in trials), 3)
               for key in trials[0]} for n,trials in results.items()}
    print(json.dumps(summary, indent=2))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
