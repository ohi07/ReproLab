"""Statistics use only the final logged epoch of completed runs."""

import csv
import io
import json
from collections import defaultdict
from statistics import mean, stdev
from threading import Lock

METRICS = ("accuracy", "f1", "loss")
plot_lock = Lock()


def compare(runs):
    groups = defaultdict(list)
    for r in runs:
        if r["status"] == "completed":
            groups[
                (r["name"], r["fingerprint"], json.dumps(r["config"], sort_keys=True))
            ].append(r)
    out = []
    for (name, fp, cfg), members in groups.items():
        row = dict(
            name=name,
            fingerprint=fp,
            config=json.loads(cfg),
            seeds=sorted(r["seed"] for r in members),
        )
        for metric in METRICS:
            values = [
                r["last"][metric] for r in members if r["last"].get(metric) is not None
            ]
            row[metric] = dict(
                n=len(values),
                mean=mean(values) if values else None,
                sd=stdev(values) if len(values) > 1 else None,
            )
        out.append(row)
    # Paired differences protect against comparing different seed mixes.
    baseline = {
        r["seed"]: r["last"]
        for r in runs
        if r["name"] == "Baseline" and r["status"] == "completed"
    }
    for row in out:
        row["paired"] = {}
        if row["name"] == "Baseline" or not baseline:
            continue
        for metric in METRICS:
            deltas = {
                run["seed"]: run["last"][metric] - baseline[run["seed"]][metric]
                for run in runs
                if run["name"] == row["name"]
                and run["status"] == "completed"
                and run["last"].get(metric) is not None
                and baseline.get(run["seed"], {}).get(metric) is not None
            }
            row["paired"][metric] = {
                "seeds": sorted(deltas),
                "delta": mean(deltas.values()) if deltas else None,
            }
    return out


def escape(s):
    special = dict(
        zip(
            "\\&%$#_{}~^",
            [
                r"\textbackslash{}",
                r"\&",
                r"\%",
                r"\$",
                r"\#",
                r"\_",
                r"\{",
                r"\}",
                r"\textasciitilde{}",
                r"\textasciicircum{}",
            ],
        )
    )
    return "".join(special.get(c, c) for c in s)


def table(data, fmt, demo):
    buf = io.StringIO()
    if fmt == "csv":
        writer = csv.writer(buf)
        writer.writerow(
            [
                "synthetic",
                "experiment",
                "dataset_sha256",
                "config",
                "seeds",
                *[m + "_" + f for m in METRICS for f in ("n", "mean", "sd")],
                *[
                    m + suffix
                    for m in METRICS
                    for suffix in ("_delta_vs_baseline", "_paired_seeds")
                ],
            ]
        )
        for r in data:
            name = r["name"]
            if name.startswith(("=", "+", "-", "@")):
                name = "'" + name
            writer.writerow(
                [
                    demo,
                    name,
                    r["fingerprint"],
                    json.dumps(r["config"], sort_keys=True),
                    " ".join(map(str, r["seeds"])),
                    *[r[m][f] for m in METRICS for f in ("n", "mean", "sd")],
                    *[
                        v
                        for m in METRICS
                        for v in (
                            r["paired"].get(m, {}).get("delta"),
                            " ".join(map(str, r["paired"].get(m, {}).get("seeds", []))),
                        )
                    ],
                ]
            )
        return buf.getvalue()

    def cell(v):
        if not v["n"]:
            return "--"
        sd = rf" \pm {v['sd']:.4f}" if v["sd"] is not None else ""
        return "$" + f"{v['mean']:.4f}" + sd + f"$ ({v['n']})"

    lines = [
        r"\begingroup\small\setlength{\tabcolsep}{3pt}\noindent",
        r"\begin{tabular}{lrrr}",
        r"\hline",
    ]
    if demo:
        lines.append(r"\multicolumn{4}{c}{Synthetic example} \\")
    lines.extend([r"Experiment & Accuracy & F1 & Loss \\", r"\hline"])
    for r in data:
        lines.append(
            " & ".join([escape(r["name"]), *[cell(r[m]) for m in METRICS]]) + r" \\"
        )
    return "\n".join(lines + [r"\hline", r"\end{tabular}", r"\endgroup", ""])


def figure(runs, metric, fmt, demo):
    from matplotlib.figure import Figure

    with plot_lock:
        fig = Figure(figsize=(6.4, 3.9), layout="constrained")
        ax = fig.subplots()
        for i, r in enumerate(runs):
            xy = [
                (p["epoch"], p[metric])
                for p in r["history"]
                if p.get(metric) is not None
            ]
            if xy:
                ax.plot(
                    *zip(*xy),
                    ls=["-", "--", "-.", ":"][i % 4],
                    label=f"{r['name']} ({r['seed']})",
                    linewidth=1.6,
                )
        if not ax.lines:
            raise ValueError("No measurements to plot")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        if demo:
            ax.set_title("Synthetic example")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        legend = ax.legend(
            frameon=False,
            fontsize=8,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
        )
        for label in legend.get_texts():
            label.set_parse_math(False)
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=400, bbox_inches="tight")
        return buf.getvalue()
