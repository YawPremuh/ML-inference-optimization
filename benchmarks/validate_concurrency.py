"""Run as python -m benchmarks.validate_concurrency from the project root."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

from benchmarks.benchmark_threads import change, settings
from benchmarks.benchmark_concurrency import summarize

LEVELS = [1, 2, 4, 8, 16]
ORDER = [(8,1,4,2), (1,2,8,4), (2,4,1,8), (4,8,2,1)]


def read_trial(folder, n):
    rows = []
    for clients in LEVELS:
        data = json.loads((folder / f"clients-{clients}.json").read_text())
        if data["clients"] != clients or sorted(x["id"] for x in data["rows"]) != list(range(320)):
            raise ValueError(f"Incomplete trial in {folder}")
        row = summarize(data, n)
        if row["errors"] or len(row["pods"]) != 2:
            raise ValueError(f"Review failed trial in {folder}")
        rows.append(row)
    return rows


def collect(root):
    from benchmarks import benchmark_concurrency as bench
    initial = settings()
    if initial not in (None, "1", "2", "4", "8"):
        raise ValueError("Unexpected thread override")
    try:
        for i, order in enumerate(ORDER):
            for n in order:
                print(f"Round {i+1}/4, intra={n}", flush=True)
                change(n)
                folder = root / f"round-{i+1}-{n}"
                bench.sweep(folder, LEVELS if i % 2 == 0 else LEVELS[::-1])
                read_trial(folder, n)
    finally:
        change(int(initial) if initial else 0)


def report(root, trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    count = len(trials[1])
    fields = ["rps","p50_ms","p95_ms","p99_ms","cores","throttled_pct"]
    out = {n:[{key:median(t[i][key] for t in runs) for key in fields}
              for i in range(5)] for n,runs in trials.items()}
    for rows in out.values():
        for x, row in zip(LEVELS,rows):
            row["clients"]=x
    (root/"medians.json").write_text(json.dumps(out,indent=2))
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(top=.81,bottom=.12,hspace=.5,wspace=.22)
    fig.text(.09,.94,"ResNet-18   /   PyTorch CPU scaling",fontsize=21,weight="bold",color="#162e48")
    fig.text(.09,.895,f"Two replicas  •  2 CPU cores per pod  •  320 requests per trial  •  {count} trial(s) per point",color="#40546b")
    for ax,(key,title) in zip(axes.flat,[("rps","Throughput (requests/s)"),("p95_ms","P95 client latency (ms)"),("p99_ms","P99 client latency (ms)"),("throttled_pct","Throttled CPU periods (%)")]):
        for n,color,marker in zip([1,2,4,8],["#00776a","#3067bc","#cb6200","#784997"],"os^D"):
            ax.plot(range(5),[row[key] for row in out[n]],color=color,marker=marker,lw=2.2,label=str(n))
        ax.set_xticks(range(5),LEVELS)
        ax.set_xlabel("Concurrent clients")
        ax.set_ylim(bottom=0)
        ax.set_title(title,loc="left",weight="bold",color="#162e48")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.23)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),title="Intra-op threads",loc="upper right",bbox_to_anchor=(.94,.985),ncol=4,frameon=False)
    fig.text(.09,.025,"Median across trials. Each client sends its next request after receiving a response. Warmup excluded.",fontsize=10,color="#40546b")
    fig.savefig(root/"scaling.png",dpi=180)
    print(root)
    for n, rows in out.items():
        print(n,"threads at 16 clients:",rows[-1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run",action="store_true",help="Change local kind deployment and restore its initial thread setting")
    group.add_argument("--report",type=Path)
    group.add_argument("--pilot",nargs=4,type=Path,metavar="DIR",help="Existing folders in 1,2,4,8 order")
    args=p.parse_args()
    root=args.report or Path("benchmarks/reports/concurrency")/f"validation-{time.time_ns()}"
    if not args.report:
        root.mkdir(parents=True)
        print(root,flush=True)
    if args.run:
        import matplotlib
        collect(root)
    if args.pilot:
        trials={n:[read_trial(folder,n)] for n,folder in zip([1,2,4,8],args.pilot)}
    else:
        trials={n:[read_trial(root/f"round-{i}-{n}",n) for i in range(1,5)] for n in (1,2,4,8)}
    report(root,trials)


if __name__=="__main__":
    main()
