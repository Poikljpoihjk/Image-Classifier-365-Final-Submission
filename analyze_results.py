from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


COMMON_METHODS = (
    "original", "autocontrast", "median", "equal_average", "entropy_weighted",
)


def valid_methods(data: pd.DataFrame) -> list[str]:
    methods = [c[len("correct_"):] for c in data.columns if c.startswith("correct_")]
    if not all(m in methods for m in COMMON_METHODS):
        missing = sorted(set(COMMON_METHODS) - set(methods))
        raise ValueError(f"predictions.csv is missing method correctness columns: {missing}")
    for method in methods:
        col = data[f"correct_{method}"]
        if col.isna().any() or not col.isin([0, 1]).all():
            raise ValueError(f"Column correct_{method} must contain only 0 and 1")
    return methods


def comparisons(methods: list[str]) -> list[tuple[str, str]]:
    contrast_pairs = [(m, "original") for m in methods if m != "original"]
    if "entropy_weighted" in methods and "equal_average" in methods:
        contrast_pairs.append(("entropy_weighted", "equal_average"))
    for m in methods:
        if m.endswith("_weighted") and m != "entropy_weighted":
            base = m[:-len("_weighted")]
            equal = base + "_equal"
            if equal in methods:
                contrast_pairs.append((m, equal))
    return list(dict.fromkeys(contrast_pairs))


def check_repeated_measures(group: pd.DataFrame) -> int:
    counts = group.groupby("image_id", sort=True).size()
    if len(counts) == 0:
        raise ValueError("Cannot analyze an empty dataset group")
    if counts.nunique() != 1:
        raise ValueError(
            "Not every image_id has the same number of tested conditions. "
            "Use a complete, balanced run for paired image-cluster bootstrap."
        )
    if group.duplicated(["image_id", "corruption", "severity"]).any():
        raise ValueError("Duplicate image_id/corruption/severity records found")
    return len(counts)


def paired_cluster_bootstrap(group: pd.DataFrame, method_pairs: list[tuple[str, str]],
                             bootstrap: int, seed: int) -> pd.DataFrame:
    if bootstrap < 200:
        raise ValueError("Use at least 200 bootstrap resamples")
    n = check_repeated_measures(group)
    method_cols = sorted({f"correct_{m}" for pair in method_pairs for m in pair})
    block_mean = group.groupby("image_id", sort=True)[method_cols].mean()
    if len(block_mean) != n:
        raise AssertionError("Unexpected image aggregation length")
    diffs = np.column_stack([
        100.0 * (block_mean[f"correct_{new}"].to_numpy(dtype=np.float64) -
                 block_mean[f"correct_{ref}"].to_numpy(dtype=np.float64))
        for new, ref in method_pairs
    ])
    
    rng = np.random.default_rng(seed)
    labels = group.groupby("image_id", sort=True)["label"]
    if not (labels.nunique() == 1).all():
        raise ValueError("The same image_id has inconsistent class labels")
    labels_by_id = labels.first().to_numpy()
    
    boot_means = np.zeros((bootstrap, len(method_pairs)), dtype=np.float64)
    for label in np.unique(labels_by_id):
        idx = np.flatnonzero(labels_by_id == label)
        n_class = len(idx)
        counts = rng.multinomial(n_class, np.repeat(1.0 / n_class, n_class), size=bootstrap)
        boot_means += counts @ diffs[idx] / n
    lows, highs = np.percentile(boot_means, [2.5, 97.5], axis=0)
    point = diffs.mean(axis=0)
    return pd.DataFrame([
        {"method": new, "reference": ref,
         "accuracy_difference_pp": round(float(point[k]), 4),
         "ci95_lower_pp": round(float(lows[k]), 4),
         "ci95_upper_pp": round(float(highs[k]), 4),
         "n_distinct_source_images": n,
         "n_image_condition_evaluations": len(group),
         "bootstrap_resamples": bootstrap,
         "ci_excludes_zero": bool(lows[k] > 0 or highs[k] < 0)}
        for k, (new, ref) in enumerate(method_pairs)
    ])


def accuracies(frame: pd.DataFrame, by: list[str], methods: list[str]) -> pd.DataFrame:
    cols = [f"correct_{method}" for method in methods]
    if by:
        means = frame.groupby(by, as_index=False, sort=True)[cols].mean()
        counts = frame.groupby(by, sort=True).size().reset_index(name="n_evaluations")
        out = means.merge(counts, on=by, validate="one_to_one")
    else:
        out = pd.DataFrame([frame[cols].mean().to_dict()])
        out["n_evaluations"] = len(frame)
    for method in methods:
        out[f"accuracy_{method}_pct"] = (100 * out[f"correct_{method}"]).round(3)
        out.drop(columns=[f"correct_{method}"], inplace=True)
    for method in methods:
        if method != "original":
            out[f"delta_{method}_vs_original_pp"] = (
                out[f"accuracy_{method}_pct"] - out["accuracy_original_pct"]
            ).round(3)
    return out


def analyze_file(results: Path, output: Path, bootstrap: int, seed: int, dataset: str | None):
    input_csv = results if results.is_file() else results / "predictions.csv"
    if not input_csv.exists():
        raise FileNotFoundError(f"Cannot find {input_csv}. Copy the analysis script into your project and use an existing results directory.")
    raw = pd.read_csv(input_csv)
    required = ["dataset", "corruption", "severity", "image_id", "label"]
    if any(c not in raw.columns for c in required):
        raise ValueError(f"Missing required columns: {set(required) - set(raw.columns)}")
    methods = valid_methods(raw)
    if dataset:
        raw = raw[raw["dataset"] == dataset].copy()
        if raw.empty:
            raise ValueError(f"No rows for dataset={dataset!r}")
    raw = raw[raw["corruption"] != "clean"].copy()
    if raw.empty:
        raise ValueError("No corrupted examples in predictions.csv")
    output.mkdir(parents=True, exist_ok=True)

    datasets = sorted(raw.dataset.unique())
    overall, by_corruption, by_severity = [], [], []
    ci_overall, ci_corruption, ci_severity = [], [], []
    all_pairs = comparisons(methods)
    for k, dname in enumerate(datasets):
        d = raw[raw.dataset == dname]
        overall.append(accuracies(d, [], methods).assign(dataset=dname))
        by_corruption.append(accuracies(d, ["corruption"], methods).assign(dataset=dname))
        by_severity.append(accuracies(d, ["severity"], methods).assign(dataset=dname))
        ci_overall.append(paired_cluster_bootstrap(d, all_pairs, bootstrap, seed+k).assign(dataset=dname))
        for i, (corr, g) in enumerate(d.groupby("corruption", sort=True)):
            ci_corruption.append(paired_cluster_bootstrap(g, all_pairs, bootstrap, seed+k*100+1+i)
                                 .assign(dataset=dname, corruption=corr))
        for i, (severity, g) in enumerate(d.groupby("severity", sort=True)):
            ci_severity.append(paired_cluster_bootstrap(g, all_pairs, bootstrap, seed+k*1000+51+i)
                               .assign(dataset=dname, severity=int(severity)))

    outputs = {
        "overall_accuracy.csv": pd.concat(overall, ignore_index=True),
        "by_corruption_accuracy.csv": pd.concat(by_corruption, ignore_index=True),
        "by_severity_accuracy.csv": pd.concat(by_severity, ignore_index=True),
        "paired_ci_overall.csv": pd.concat(ci_overall, ignore_index=True),
        "paired_ci_by_corruption.csv": pd.concat(ci_corruption, ignore_index=True),
        "paired_ci_by_severity.csv": pd.concat(ci_severity, ignore_index=True),
    }
    for filename, table in outputs.items():
        table.to_csv(output / filename, index=False)
    report = {
        "input_csv": str(input_csv.resolve()),
        "dataset_names": datasets, "methods": methods,
        "bootstrap_resamples": bootstrap, "seed": seed,
        "unit_of_resampling": "source image_id clusters resampled within class label, not individual corruption/severity rows",
        "interpretation": "95% percentile cluster bootstrap CI, conditional on sampled images and fixed corruption/severity settings; exploratory, not multiplicity-adjusted",
        "not_computed": "two-view ensemble comparisons cannot be reconstructed from old results without full per-class probabilities; re-run enhanced run_experiment.py"
    }
    (output / "analysis_config.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = ["# CLIP corruption-robustness analysis", "",
          f"Input: `{input_csv}`", "",
          "Intervals are paired, class-stratified, source-image cluster bootstrap 95% percentile intervals.",
          "Each cluster retains its measured corruption/severity conditions; this does not treat 45,000 records as independent photographs.",
          "Corruption types and severity settings are fixed. These exploratory CIs are not corrected for multiple testing.", ""]
    for dname in datasets:
        md.append(f"## {dname.upper()}")
        md += ["", "### Accuracy (%)", "", "| Method | Accuracy |", "|---|---:|"]
        row = outputs["overall_accuracy.csv"].query("dataset == @dname").iloc[0]
        for method in methods:
            md.append(f"| {method.replace('_', ' ')} | {row[f'accuracy_{method}_pct']:.3f}% |")
        md += ["", "### Paired accuracy differences (percentage points)", "",
               "| Method | Versus | Difference | 95% CI | Distinct images |",
               "|---|---|---:|---:|---:|"]
        sub = outputs["paired_ci_overall.csv"]
        for _, r in sub[sub.dataset == dname].iterrows():
            md.append(f"| {r.method} | {r.reference} | {r.accuracy_difference_pp:+.3f} | "
                      f"[{r.ci95_lower_pp:+.3f}, {r.ci95_upper_pp:+.3f}] | "
                      f"{r.n_distinct_source_images:,} |")
        md += ["", "### Individual view effects by corruption", "",
               "See `by_corruption_accuracy.csv` for all categories. In particular compare "
               "`accuracy_autocontrast_pct` to `accuracy_original_pct` for contrast; "
               "and `accuracy_median_pct` to `accuracy_original_pct` for impulse noise.", ""]
    (output / "analysis_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nAnalyzed {len(raw):,} corrupted image-condition evaluations in {len(datasets)} dataset(s).")
    for dname in datasets:
        row = outputs["overall_accuracy.csv"].query("dataset == @dname").iloc[0]
        print(f"\n{dname.upper()} ACCURACY:")
        for method in methods:
            print(f"  {method:32s} {row[f'accuracy_{method}_pct']:8.3f}%")
        ci = outputs["paired_ci_overall.csv"]
        ci = ci[ci.dataset == dname]
        print(f"\n{dname.upper()} PAIRED 95% BOOTSTRAP CONFIDENCE INTERVALS (pp):")
        for _, r in ci.iterrows():
            print(f"  {r.method:32s} vs {r.reference:17s} "
                  f"{r.accuracy_difference_pp:+8.3f}  "
                  f"[{r.ci95_lower_pp:+.3f}, {r.ci95_upper_pp:+.3f}]")
        c = outputs["by_corruption_accuracy.csv"]
        for corruption, method in [("contrast", "autocontrast"), ("impulse_noise", "median")]:
            row = c[(c.dataset == dname) & (c.corruption == corruption)]
            if len(row):
                delta = float(row.iloc[0][f"delta_{method}_vs_original_pp"])
                print(f"  {corruption}: {method} vs original = {delta:+.3f} percentage points")
    print(f"\nSaved tables to {output.resolve()}")
    print("NOTE: Confidence intervals are exploratory and do not adjust for testing many comparisons.")
    return outputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Folder containing predictions.csv, or full CSV path")
    parser.add_argument("--output", type=Path, default=Path("results/analysis"))
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default=None)
    parser.add_argument("--bootstrap", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze_file(args.results, args.output, args.bootstrap, args.seed, args.dataset)
