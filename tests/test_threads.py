import pytest
from app.runtimes import pytorch_runtime as runtime
from app.metrics import registry
from benchmarks import benchmark_threads as bench


@pytest.mark.parametrize("raw", ["0", "-1", "1.5", "65", ""])
def test_invalid_threads(monkeypatch, raw):
    monkeypatch.setenv("TORCH_INTRA_THREADS", raw)
    with pytest.raises(ValueError):
        runtime.configure_threads()


@pytest.mark.parametrize("raw", [None, "1", "2", "4"])
def test_config(monkeypatch, raw):
    calls = []
    monkeypatch.setattr(runtime.torch, "set_num_threads", calls.append)
    monkeypatch.setattr(runtime.torch, "get_num_threads", lambda: calls[-1] if calls else 8)
    monkeypatch.delenv("TORCH_INTRA_THREADS", raising=False)
    if raw:
        monkeypatch.setenv("TORCH_INTRA_THREADS", raw)
    runtime.configure_threads()
    assert calls == ([int(raw)] if raw else [])
    assert registry.get_sample_value("ml_torch_threads", {"pool":"intra"}) == int(raw or 8)


def test_summary():
    def snap(n):
        return {p: {'ml_torch_threads{pool="intra"}':2,'ml_torch_threads{pool="inter"}':8,
                    'ml_cgroup_cpu_limit_cores':2,'ml_cgroup_memory_bytes':1048576,
                    'ml_cgroup_cpu_seconds_total':n,'ml_cgroup_cpu_periods_total':10*n,
                    'ml_cgroup_cpu_throttled_periods_total':n} for p in "ab"}
    row=dict(before=snap(5),after=snap(10),elapsed=10,errors=[],
             samples=[("ab"[i%2],i) for i in range(1,201)])
    assert bench.summarize(row,2,8)==dict(p50_ms=100.5,p95_ms=190,p99_ms=198,
        rps=20,cores=1,throttled_pct=10,end_mib_per_pod=1)
    with pytest.raises(RuntimeError):
        bench.summarize(row,4,8)


def test_restore_on_failure(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "images").mkdir()
    (tmp_path / "images/dog2.jpg").write_bytes(b"test")
    calls=[]
    def fake(*args, **kwargs):
        if args[0]=="exec":
            return 'ml_torch_threads{pool="intra"} 8.0\nml_torch_threads{pool="inter"} 8.0'
        calls.append(args[0])
    monkeypatch.setattr(bench,"k",fake)
    monkeypatch.setattr(bench,"replicas",lambda: {"a":"x","b":"y"})
    monkeypatch.setattr(bench,"settings",iter([None,None,"1"]).__next__)
    monkeypatch.setattr(bench,"change",calls.append)
    monkeypatch.setattr("sys.argv",["test","--run"])
    with pytest.raises(ValueError):
        bench.main()
    assert calls[-2:]==[0,"delete"]
