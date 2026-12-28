"""Read the serving container's cgroup v2 counters at scrape time."""
from pathlib import Path
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily


class Resources:
    def __init__(self, root=Path("/sys/fs/cgroup")):
        self.root = root

    def collect(self):
        def fields(name):
            return dict(line.split() for line in (self.root / name).read_text().splitlines())

        try:
            cpu = fields("cpu.stat")
            quota, period = (self.root / "cpu.max").read_text().split()
            usage = int((self.root / "memory.current").read_text())
            limit = (self.root / "memory.max").read_text().strip()
            events = fields("memory.events")
            counters = [
                ("cpu_seconds", "CPU time in seconds.", int(cpu["usage_usec"]) / 1e6),
                ("cpu_periods", "CPU quota periods.", int(cpu["nr_periods"])),
                ("cpu_throttled_periods", "Periods with CPU throttling.", int(cpu["nr_throttled"])),
                ("oom_kills", "OOM kills in this cgroup.", int(events["oom_kill"])),
            ]
            gauges = [("memory_bytes", "Memory charged including cache.", usage)]
            if quota != "max":
                gauges.append(("cpu_limit_cores", "CPU quota in cores.", int(quota) / int(period)))
            if limit != "max":
                gauges.append(("memory_limit_bytes", "Memory limit.", int(limit)))
        except (OSError, KeyError, ValueError, ZeroDivisionError):
            yield GaugeMetricFamily("ml_cgroup_available", "Readable cgroup v2 accounting.", value=0)
            return
        yield GaugeMetricFamily("ml_cgroup_available", "Readable cgroup v2 accounting.", value=1)
        for name, help_text, value in counters:
            yield CounterMetricFamily("ml_cgroup_" + name, help_text, value=value)
        for name, help_text, value in gauges:
            yield GaugeMetricFamily("ml_cgroup_" + name, help_text, value=value)
