"""Diagnostic only. Drop one round from one report at a time."""
import argparse
import json
from pathlib import Path

from benchmarks.baseline import summarize



def analyze(base, candidate, limits):
    from benchmarks.compare import _compare
    return omissions(base, candidate, limits, _compare(base, candidate, limits))


def omissions(base, candidate, limits, rows):
    n = base["rounds"]
    if n < 4:
        raise ValueError("At least four rounds required")
    counts = {(name, key): 0 for name, key, *_, status in rows if status != "INFO"}
    failures = []
    for side, report in enumerate((base, candidate)):
        for i in range(n):
            failed = False
            for name, result in report["results"].items():
                trials = result["trials"]
                reduced = summarize(trials[:i] + trials[i+1:])
                for key, limit in limits.items():
                    before = base["results"][name]["metrics"] if side else reduced
                    after = reduced if side else candidate["results"][name]["metrics"]
                    delta = (after[key]["median"] / before[key]["median"] - 1) * 100
                    if (-delta if key == "throughput_rps" else delta) > limit + 1e-9:
                        counts[name, key] += 1
                        failed = True
            if failed:
                failures.append(("candidate" if side else "reference", i + 1))
    return any(row[-1] == "FAIL" for row in rows), failures, counts


def assess(base, candidate, limits, rows):
    failed, failures, _ = omissions(base, candidate, limits, rows)
    checks = 2 * base["rounds"]
    flips = checks - len(failures) if failed else len(failures)
    return {"checks": checks, "verdict_changes": flips}


def main():
    from benchmarks.compare import DEFAULT_POLICY, load_policy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    args = parser.parse_args()
    try:
        base = json.loads(args.reference.read_text())
        candidate = json.loads(args.candidate.read_text())
        original, failures, counts = analyze(base, candidate, load_policy(args.policy))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    total = 2 * base["rounds"]
    flips = total - len(failures) if original else len(failures)
    print("Full result:", "REGRESSION" if original else "PASS")
    print(f"Verdict changes: {flips}/{total}")
    for (runtime, key), count in counts.items():
        print(f"{runtime} {key}: {count}/{total} failures")
    print("Diagnostic only. Counts are overlapping sensitivity checks, not probabilities.")


if __name__ == "__main__":
    main()
