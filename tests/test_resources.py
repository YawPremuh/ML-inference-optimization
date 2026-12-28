from prometheus_client import CollectorRegistry
from app.resources import Resources


def test_cgroup(tmp_path):
    registry = CollectorRegistry()
    registry.register(Resources(tmp_path))
    sample = registry.get_sample_value
    assert sample("ml_cgroup_available") == 0
    for name, data in {
        "cpu.stat": "usage_usec 1500000\nnr_periods 20\nnr_throttled 3",
        "cpu.max": "200000 100000", "memory.current": "512",
        "memory.max": "1024", "memory.events": "oom_kill 0",
    }.items():
        (tmp_path / name).write_text(data)
    assert sample("ml_cgroup_available") == 1
    assert sample("ml_cgroup_cpu_seconds_total") == 1.5
    assert sample("ml_cgroup_cpu_limit_cores") == 2
    assert sample("ml_cgroup_cpu_throttled_periods_total") == 3
    assert sample("ml_cgroup_memory_bytes") == 512
    assert sample("ml_cgroup_memory_limit_bytes") == 1024
    (tmp_path / "memory.max").write_text("max")
    assert sample("ml_cgroup_memory_limit_bytes") is None
    assert sample("ml_cgroup_available") == 1
