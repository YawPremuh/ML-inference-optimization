import json
from unittest.mock import MagicMock

import pytest
from benchmarks import benchmark_http as bench


def test_json_report(tmp_path, monkeypatch, capsys):
    session = MagicMock()
    monkeypatch.setattr(bench.requests, "Session", lambda: session)
    client = session.__enter__.return_value
    client.get.return_value.json.side_effect = [
        {"runtime": "PyTorchRuntime"}, {"runtime": "PyTorchRuntime", "warmup": "model"},
        {"runtime": "ONNXRuntime"}, {"runtime": "ONNXRuntime", "warmup": "model"}
    ]
    reply = client.post.return_value
    reply.json.return_value = {"predictions": [{"Class": "German shepherd"}]}
    reply.headers = {"Server-Timing": "decode;dur=1, preprocess;dur=2, inference;dur=6, postprocess;dur=0.5, total;dur=10"}
    path = tmp_path / "results" / "test.json"
    bench.main(["--output", str(path)])
    report = json.loads(path.read_text())
    assert report["schema_version"] == 2
    assert "git_commit" in report["client"]
    console = capsys.readouterr().out
    assert set(report["results"]) == {"PyTorch", "ONNX"}
    assert client.post.call_count == 2 * (bench.NUM_REQUESTS + bench.WARMUP_REQUESTS)
    for result in report["results"].values():
        assert result["server"]["runtime"] == result["runtime"]
        assert len(result["samples_ms"]) == bench.NUM_REQUESTS
        assert result["latency_ms"]["total"]["p95"] == 10
        assert result["inference_share_pct"] == 60
        assert f"Throughput: {result['throughput_rps']:.2f} requests/sec" in console
        for stage, metrics in result["latency_ms"].items():
            assert f"{stage:<16}{metrics['p50']:>12.3f}{metrics['p95']:>12.3f}{metrics['p99']:>12.3f}" in console


def test_preserve_report(tmp_path):
    path = tmp_path / "existing.json"
    path.write_text("original")
    with pytest.raises(SystemExit):
        bench.main(["--output", str(path)])
    assert path.read_text() == "original"


def test_queue_time_excluded_from_overhead():
    client = MagicMock()
    reply = client.post.return_value
    reply.json.return_value = {"predictions": [{"Class": "German shepherd"}]}
    reply.headers = {"Server-Timing": (
        "queue;dur=8, decode;dur=1, preprocess;dur=2, inference;dur=6, "
        "postprocess;dur=0.5, total;dur=18"
    )}
    result = bench.send_request(client, "http://test", b"input")
    assert result["queue"] == 8
    assert result["overhead"] == 0.5
