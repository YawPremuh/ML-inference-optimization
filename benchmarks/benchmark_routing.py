"""Run from repository root with python benchmarks/benchmark_routing.py."""
import subprocess
from pathlib import Path

CLIENT = r'''
import http.client, json, time, sys, statistics, math
image = sys.stdin.buffer.read()
body = (b'--sample\r\nContent-Disposition: form-data; name="file"; filename="dog2.jpg"\r\n'
        b'Content-Type: image/jpeg\r\n\r\n' + image + b'\r\n--sample--\r\n')
expected = set(sys.argv[1:])
samples = {pod: [] for pod in expected}
errors = []
for i in range(110):
    conn = http.client.HTTPConnection("ml-inference", 80, timeout=10)
    start = time.perf_counter()
    try:
        conn.request("POST", "/predict", body, {"Content-Type": "multipart/form-data; boundary=sample", "Connection": "close"})
        response = conn.getresponse()
        data = response.read()
        ms = (time.perf_counter()-start)*1000
        pod = response.getheader("X-Pod-Name")
        if response.status != 200 or pod not in expected:
            raise ValueError((response.status, pod))
        if json.loads(data)["predictions"][0]["Class"] != "German shepherd":
            raise ValueError("unexpected prediction")
        if i >= 10:
            samples[pod].append(ms)
    except Exception as exc:
        if i < 10:
            raise
        errors.append([i-9, str(exc)])
    finally:
        conn.close()
for pod, times in sorted(samples.items()):
    print(pod, len(times), "requests")
    if times:
        print("Median %.2f ms, nearest-rank p95 %.2f ms" % (statistics.median(times), sorted(times)[math.ceil(.95*len(times))-1]))
print("Failures", len(errors), "of 100", errors[:3])
sys.exit(int(bool(errors) or not all(samples.values())))
'''

if __name__ == "__main__":
    import json
    cmd = ["kubectl", "--context", "kind-ml-inference", "-n", "default"]
    slices = json.loads(subprocess.check_output(cmd + [
        "get", "endpointslices", "-l", "kubernetes.io/service-name=ml-inference", "-o", "json"]))
    pods = sorted({e["targetRef"]["name"] for s in slices["items"]
                   for e in s["endpoints"] if e["conditions"].get("ready")})
    if len(pods) != 2:
        raise SystemExit(f"Expected two ready endpoints, found {pods}")
    subprocess.run(cmd + ["exec", "-i", pods[0], "--", "python", "-c", CLIENT, *pods],
                   input=Path("images/dog2.jpg").read_bytes(), check=True)
