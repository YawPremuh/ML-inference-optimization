"""Compare two multi-round HTTP reports. Exit 0 pass, 1 regression, 2 invalid."""
import argparse
import json
from pathlib import Path

from benchmarks.baseline import summarize

# Provisional limits on degradation of the median across rounds.
LIMITS = {"total_p95_ms": 15, "throughput_rps": 10}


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


def compare(base, candidate):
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
            if key in LIMITS:
                status = "FAIL" if degradation > LIMITS[key] + 1e-9 else "PASS"
            rows.append((name, key, before, after, change, status))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        rows = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print("Runtime   Metric                 Baseline  Candidate   Change  Status")
    for name, key, before, after, change, status in rows:
        print(f"{name:9} {key:21} {before:9.3f} {after:10.3f} {change:+8.2f}%  {status}")
    failed = any(row[-1] == "FAIL" for row in rows)
    print("REGRESSION" if failed else "PASS")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
