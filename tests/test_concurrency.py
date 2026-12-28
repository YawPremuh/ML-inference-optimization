import pytest
from benchmarks.benchmark_concurrency import summarize


def test_failed_requests_excluded_from_goodput():
    def point(n):
        return {"p": {'ml_torch_threads{pool="intra"}':8, "ml_cgroup_cpu_limit_cores":2,
                      "ml_cgroup_cpu_seconds_total":n, "ml_cgroup_cpu_periods_total":10*n,
                      "ml_cgroup_cpu_throttled_periods_total":2*n}}
    data = dict(clients=2, before=point(3), after=point(5), elapsed=2,
                rows=[dict(pod="p", ms=i) for i in range(1,101)]+[dict(error="timeout",ms=5000)])
    result = summarize(data, 8)
    assert result["errors"] == 1
    assert result["rps"] == 50
    assert result["p95_ms"] == 95
    assert result["throttled_pct"] == 20
    with pytest.raises(RuntimeError):
        summarize(data, 1)
