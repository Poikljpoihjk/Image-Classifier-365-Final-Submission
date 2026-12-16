from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def create_plots(tables, outdir):
    outdir = Path(outdir)
    severity = tables["by_severity"]
    corruption = tables["by_corruption"]
    for name in sorted(set(severity.get("dataset", []))):
        subset = severity[severity.dataset == name]
        fig, ax = plt.subplots(figsize=(8, 4.6))
        for method, frame in subset.groupby("method"):
            frame = frame.sort_values("severity")
            ax.plot(frame.severity, frame.accuracy_percent, marker="o", label=method.replace("_", " "))
        ax.set_xlabel("Corruption severity (1 = mild, 5 = severe)")
        ax.set_ylabel("Top-1 accuracy (%)")
        ax.set_title(f"{name.upper()}: accuracy by severity")
        ax.set_xticks([1,2,3,4,5]); ax.set_ylim(0,100); ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout(); fig.savefig(outdir / f"{name}_accuracy_by_severity.png", dpi=175)
        plt.close(fig)
        sub = corruption[corruption.dataset == name]
        pivot = sub.pivot(index="corruption", columns="method", values="accuracy_percent")
        methods = [m for m in ("original", "equal_average", "entropy_weighted") if m in pivot.columns]
        if methods:
            x = np.arange(len(pivot))
            fig, ax = plt.subplots(figsize=(max(8, len(pivot)*.8), 5))
            width = .82 / len(methods)
            for i, method in enumerate(methods):
                ax.bar(x + (i - (len(methods)-1)/2)*width, pivot[method], width, label=method.replace("_", " "))
            ax.set_xticks(x); ax.set_xticklabels(pivot.index, rotation=45, ha="right")
            ax.set_ylabel("Top-1 accuracy (%)"); ax.set_ylim(0,100)
            ax.set_title(f"{name.upper()}: accuracy by corruption (average of tested severities)")
            ax.legend(fontsize=8); fig.tight_layout()
            fig.savefig(outdir / f"{name}_accuracy_by_corruption.png", dpi=175)
            plt.close(fig)
