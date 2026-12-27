import json
import pytest
from benchmarks.compare import load_policy

@pytest.mark.parametrize("payload", [
    '{}',
    '{"total_p95_ms":15,"throughput_rps":10,"typo":1}',
    '{"total_p95_ms":15,"throughput_rps":10,"throughput_rps":5}',
    '{"total_p95_ms":true,"throughput_rps":10}',
    '{"total_p95_ms":NaN,"throughput_rps":10}',
    '{"total_p95_ms":15,"throughput_rps":100}',
    '{"total_p95_ms":-1,"throughput_rps":10}',
])
def test_invalid_policy(tmp_path, payload):
    path = tmp_path / "limits.json"
    path.write_text(payload)
    with pytest.raises(ValueError):
        load_policy(path)


def test_optional_metric(tmp_path):
    path = tmp_path / "limits.json"
    limits = dict(total_p95_ms=0, throughput_rps=5, client_p99_ms=12.5)
    path.write_text(json.dumps(limits))
    assert load_policy(path) == limits
