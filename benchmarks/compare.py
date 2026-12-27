"""Compare two multi-round HTTP reports. Exit 0 pass, 1 regression, 2 invalid, 3 inconclusive."""
import argparse
import math
import json
from pathlib import Path

from benchmarks.baseline import summarize
from benchmarks.reporting import write_reports
from benchmarks.sensitivity import assess

DEFAULT_POLICY = Path(__file__).with_name("thresholds.json")
REQUIRED = {"total_p95_ms", "throughput_rps"}
SUPPORTED = {"throughput_rps"} | {
    f"{stage}_{quantile}_ms" for stage in ("total", "client", "inference")
    for quantile in ("p50", "p95", "p99")
}


def load_policy(path):
    """Limits are maximum allowed percentage degradations, inclusive."""
    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate policy key")
        return values

    limits = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    if not isinstance(limits, dict) or not REQUIRED.issubset(limits):
        raise ValueError("Policy requires total_p95_ms and throughput_rps")
    for key, value in limits.items():
        if key not in SUPPORTED:
            raise ValueError(f"Unknown policy metric: {key}")
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Expected finite nonnegative percentage for {key}")
        if key == "throughput_rps" and value >= 100:
            raise ValueError("Throughput drop limit must be below 100%")
    return limits


def validate(report):
    if report.get("kind") != "http_baseline" or report.get("schema_version") != 1:
        raise ValueError("Use python -m benchmarks.baseline for BOTH reports")
    client = report["client"]
    if not client.get("git_commit") or client.get("source_dirty") is not False:
        raise ValueError("Missing commit or dirty source")
    rounds = report["rounds"]
    if type(rounds) is not int or rounds < 2 or rounds % 2:
        raise ValueError("Expected an even number of rounds")
    if set(report["results"]) != {"PyTorch", "ONNX"}:
        raise ValueError("Missing or unexpected backend")
    for name, result in report["results"].items():
        trials = result["trials"]
        if len(trials) != rounds:
            raise ValueError(f"{name}: incomplete rounds")
        for row in trials:
            if row["server"] != result["server"] or row["runtime"] != name + "Runtime":
                raise ValueError(f"{name}: inconsistent runtime metadata")
            if len(row["samples_ms"]) != report["workload"]["measured_requests"]:
                raise ValueError(f"{name}: sample count mismatch")
        if summarize(trials) != result["metrics"]:
            raise ValueError(f"{name}: summary disagrees with trial metrics")


def compare(base, candidate, policy=DEFAULT_POLICY):
    return _compare(base, candidate, load_policy(policy))


def _compare(base, candidate, limits):
    for report in (base, candidate):
        validate(report)
    for key in ("rounds", "workload"):
        if base[key] != candidate[key]:
            raise ValueError(f"Incompatible {key}")
    for key in ("python", "numpy", "requests"):
        if base["client"][key] != candidate["client"][key]:
            raise ValueError(f"Client {key} changed")
    rows = []
    for name, old in base["results"].items():
        new = candidate["results"][name]
        if old["server"] != new["server"]:
            raise ValueError(f"{name}: server configuration changed")
        for key, metric in old["metrics"].items():
            before = metric["median"]
            after = new["metrics"][key]["median"]
            change = (after / before - 1) * 100
            degradation = -change if key == "throughput_rps" else change
            status = "INFO"
            if key in limits:
                status = "FAIL" if degradation > limits[key] + 1e-9 else "PASS"
            rows.append((name, key, before, after, change, status))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY,
                        help="JSON percentage limits (default: thresholds.json)")
    parser.add_argument("--report-dir", type=Path, help="New directory for JSON and Markdown")
    parser.add_argument("--check-stability", action="store_true",
                        help="Exit 3 if omitting any one round changes the overall verdict")
    args = parser.parse_args(argv)
    try:
        base = json.loads(args.baseline.read_text())
        candidate = json.loads(args.candidate.read_text())
        limits = load_policy(args.policy)
        rows = _compare(base, candidate, limits)
        stability = assess(base, candidate, limits, rows) if args.check_stability else None
        verdict = "REGRESSION" if any(r[-1] == "FAIL" for r in rows) else "PASS"
        if stability and stability["verdict_changes"]:
            verdict = "INCONCLUSIVE"
        if args.report_dir:
            write_reports(args.report_dir, base, candidate, limits, rows, verdict, stability)
            print(f"Reports saved in {args.report_dir}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print("Runtime   Metric                 Baseline  Candidate   Change  Status")
    for name, key, before, after, change, status in rows:
        print(f"{name:9} {key:21} {before:9.3f} {after:10.3f} {change:+8.2f}%  {status}")
    if stability:
        print(f"Verdict changes: {stability['verdict_changes']}/{stability['checks']}")
    if verdict == "INCONCLUSIVE":
        print("Collect fresh reference and candidate runs before deciding.")
    print(verdict)
    return {"PASS": 0, "REGRESSION": 1, "INCONCLUSIVE": 3}[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
