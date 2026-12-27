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


@pytest.mark.parametrize("rate,code", [(100, 0), (80, 1)])
def test_cli_reports(tmp_path, rate, code):
    import json
    from benchmarks.compare import main

    base, new = tmp_path / "a.json", tmp_path / "b.json"
    base.write_text(json.dumps(report()))
    candidate = report()
    result = candidate["results"]["ONNX"]
    for trial in result["trials"]:
        trial["throughput_rps"] = rate
    result["metrics"] = summarize(result["trials"])
    new.write_text(json.dumps(candidate))
    out = tmp_path / "run"
    args = [str(base), str(new), "--report-dir", str(out)]
    assert main(args) == code
    data = json.loads((out / "comparison.json").read_text())
    assert len(data["metrics"]) == 20
    assert data["checks"] == 4 and data["failures"] == code
    assert data["status"] == ("REGRESSION" if code else "PASS")
    assert data["status"] in (out / "comparison.md").read_text()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("rates,expected", [
    ([100]*6, 0), ([80]*6, 12), ([80]*3 + [100]*3, 3)
])
def test_sensitivity(rates, expected):
    from benchmarks.sensitivity import analyze
    base, candidate = report(), report()
    result = candidate["results"]["PyTorch"]
    for trial, rate in zip(result["trials"], rates):
        trial["throughput_rps"] = rate
    result["metrics"] = summarize(result["trials"])
    original, failures, counts = analyze(base, candidate, {"throughput_rps": 10})
    assert len(failures) == counts["PyTorch", "throughput_rps"] == expected
    assert counts["ONNX", "throughput_rps"] == 0
    assert original == (expected == 12)


@pytest.mark.parametrize("slow,code,status", [
    (0, 0, "PASS"), (3, 3, "INCONCLUSIVE"), (6, 1, "REGRESSION")
])
def test_stable_cli(tmp_path, slow, code, status, capsys):
    import json
    from benchmarks.compare import main
    base, new = tmp_path / "a.json", tmp_path / "b.json"
    base.write_text(json.dumps(report()))
    candidate = report()
    result = candidate["results"]["ONNX"]
    for trial in result["trials"][:slow]:
        trial["throughput_rps"] = 80
    result["metrics"] = summarize(result["trials"])
    new.write_text(json.dumps(candidate))
    out = tmp_path / "run"
    assert main([str(base), str(new), "--report-dir", str(out), "--check-stability"]) == code
    assert capsys.readouterr().out.strip().endswith(status)
    data = json.loads((out / "comparison.json").read_text())
    assert data["status"] == status
    assert data["stability"]["verdict_changes"] == (3 if slow == 3 else 0)
    assert status in (out / "comparison.md").read_text()
