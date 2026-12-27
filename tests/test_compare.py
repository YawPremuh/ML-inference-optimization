from copy import deepcopy

import pytest
from benchmarks.baseline import summarize
from benchmarks.compare import compare


def report():
    results = {}
    for name in ("PyTorch", "ONNX"):
        server = {"runtime": name + "Runtime"}
        trial = dict(runtime=server["runtime"], server=server, throughput_rps=100,
                     samples_ms=[{}]*100, latency_ms={stage: dict(p50=80, p95=100, p99=140)
                     for stage in ("total", "client", "inference")})
        trials = [deepcopy(trial) for _ in range(6)]
        results[name] = dict(server=server, trials=trials, metrics=summarize(trials))
    return dict(schema_version=1, kind="http_baseline", rounds=6, results=results,
                workload=dict(measured_requests=100), client=dict(git_commit="a",
                source_dirty=False, python="3", numpy="2", requests="2"))


@pytest.mark.parametrize("p95,rps,count,expected", [
    (115, 90, 6, set()),
    (130, 70, 1, set()),
    (116, 100, 6, {"total_p95_ms"}),
    (100, 89, 6, {"throughput_rps"}),
])
def test_limits(p95, rps, count, expected):
    candidate = report()
    candidate["client"]["git_commit"] = "b"
    result = candidate["results"]["ONNX"]
    for trial in result["trials"][:count]:
        trial["latency_ms"]["total"]["p95"] = p95
        trial["throughput_rps"] = rps
    result["metrics"] = summarize(result["trials"])
    assert {(r[0], r[1]) for r in compare(report(), candidate) if r[-1] == "FAIL"} == {
        ("ONNX", key) for key in expected}


@pytest.mark.parametrize("field", ["dirty", "workload", "server", "missing", "summary"])
def test_invalid(field):
    candidate = report()
    result = candidate["results"]["PyTorch"]
    if field == "dirty":
        candidate["client"]["source_dirty"] = True
    elif field == "workload":
        candidate["workload"]["concurrency"] = 2
    elif field == "server":
        result["server"]["threads"] = 2
    elif field == "missing":
        result["trials"].pop()
    else:
        result["metrics"]["total_p95_ms"]["median"] = 1
    with pytest.raises(ValueError):
        compare(report(), candidate)
