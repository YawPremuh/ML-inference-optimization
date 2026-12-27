import pytest
from benchmarks import baseline as base


def row(x):
    return dict(server={"threads": 4}, samples_ms=[{}]*base.http.NUM_REQUESTS,
                throughput_rps=x, latency_ms={s: dict(p50=x, p95=x, p99=x)
                for s in ("total", "client", "inference")})


def test_balanced_order(monkeypatch):
    calls = []
    def run(name, url, image):
        calls.append(name)
        return row(len(calls))
    monkeypatch.setattr(base.http, "benchmark", run)
    monkeypatch.setattr(base.http, "client_info", lambda: dict(git_commit="abc", source_dirty=False))
    results = base.collect(2)["results"]
    assert calls == ["PyTorch", "ONNX", "ONNX", "PyTorch"]
    assert results["PyTorch"]["metrics"]["throughput_rps"] == dict(median=2.5, min=1, max=4)
    assert results["ONNX"]["metrics"]["total_p95_ms"]["min"] == 2


def test_dirty(monkeypatch):
    monkeypatch.setattr(base.http, "client_info", lambda: dict(git_commit="abc", source_dirty=True))
    with pytest.raises(ValueError, match="Commit"):
        base.collect(2)


def test_changed_server():
    b = row(1)
    b["server"]["threads"] = 2
    with pytest.raises(ValueError, match="configuration"):
        base.summarize([row(1), b])


def test_incomplete():
    b = row(1)
    b["samples_ms"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        base.summarize([b])


def test_nan():
    with pytest.raises(ValueError, match="Invalid"):
        base.summarize([row(float("nan"))])
