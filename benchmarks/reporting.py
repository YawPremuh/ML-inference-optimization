"""Render the exact comparison used for the CLI exit status."""
import json
from datetime import datetime, timezone


def write_reports(directory, base, candidate, limits, rows, status, stability):
    metrics = [
        dict(runtime=name, metric=key, baseline=before, candidate=after,
             change_pct=change, max_degradation_pct=limits.get(key), status=status)
        for name, key, before, after, change, status in rows
    ]
    checks = [m for m in metrics if m["status"] != "INFO"]
    failures = sum(m["status"] == "FAIL" for m in checks)
    report = dict(schema_version=2 if stability else 1, generated_utc=datetime.now(timezone.utc).isoformat(),
                  status=status, checks=len(checks), failures=failures,
                  baseline_commit=base["client"]["git_commit"],
                  candidate_commit=candidate["client"]["git_commit"],
                  rounds=base["rounds"], workload=base["workload"], metrics=metrics)
    lines = ["# Inference performance comparison", "",
             f"**{status}** — {failures} of {len(checks)} checks failed.", "",
             f"Values are medians across {base['rounds']} rounds. "
             "Latency is in ms and throughput is in requests/s.", ""]
    if stability:
        report["stability"] = stability
        lines += [f"After omitting one round, the overall verdict changed in "
                  f"{stability['verdict_changes']} of {stability['checks']} checks. "
                  "The table shows the full sample.", ""]
        if status == "INCONCLUSIVE":
            lines += ["Collect fresh reference and candidate runs before deciding.", ""]
    if base == candidate:
        lines += ["Identical input reports. This checks the comparator only.", ""]
    for title, group in [("Policy checks", checks),
                         ("Other metrics", [m for m in metrics if m["status"] == "INFO"])]:
        if not group:
            continue
        lines += [f"## {title}", "",
                  "| Runtime | Metric | Baseline | Candidate | Change | Allowed | Status |",
                  "|---|---|---:|---:|---:|---:|---|"]
        for m in group:
            limit = m["max_degradation_pct"]
            allowed = "—"
            if limit is not None:
                direction = "drop" if m["metric"] == "throughput_rps" else "rise"
                allowed = f"{limit:g}% {direction}"
            lines.append(f"| {m['runtime']} | {m['metric']} | {m['baseline']:.3f} | "
                         f"{m['candidate']:.3f} | {m['change_pct']:+.2f}% | "
                         f"{allowed} | {m['status']} |")
        lines.append("")
    payload = json.dumps(report, indent=2, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "comparison.json").write_text(payload + "\n", encoding="utf-8")
    (directory / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
