"""One registry per serving process. Kubernetes supplies pod labels at scrape time."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from app.resources import Resources

registry = CollectorRegistry()
registry.register(Resources())
threads = Gauge(
    "ml_torch_threads", "PyTorch thread settings at model initialization.",
    ["pool"], registry=registry,
)
requests = Counter(
    "ml_prediction_requests_total", "Prediction requests by HTTP status.",
    ["runtime", "status"], registry=registry,
)
active = Gauge(
    "ml_prediction_in_flight", "Prediction requests currently being handled.",
    ["runtime"], registry=registry,
)
latency = Histogram(
    "ml_prediction_duration_seconds",
    "Completed prediction stages in seconds. Total ends at response start.",
    ["runtime", "stage"], registry=registry,
    buckets=(.00005, .0001, .0005, .001, .0025, .005, .01, .015, .02,
             .025, .05, .075, .1, .15, .2, .25, .4, .5, 1, 2, 5, 10),
)


def record(runtime, status, timings):
    requests.labels(runtime, str(status)).inc()
    for stage in ("queue", "decode", "preprocess", "inference", "postprocess", "total"):
        if stage in timings:
            latency.labels(runtime, stage).observe(timings[stage] / 1000)
