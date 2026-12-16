from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from core import FrozenCLIP, METHOD_NAMES, predicted_class_indices
from datasets import (CORRUPTIONS, CORRUPTION_FAMILIES, class_names_for,
                      find_c_root, load_cifar_c_labels, open_corruption, stratified_indices)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class ViewsDataset(Dataset):
    def __init__(self, images, indices, labels, preprocess, offset=0, resnet_transform=None):
        self.images, self.indices, self.labels = images, indices, labels
        self.offset, self.preprocess = offset, preprocess
        self.resnet_transform = resnet_transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position]); raw = self.images[self.offset + idx]
        image = Image.fromarray(np.array(raw, dtype=np.uint8, copy=True), mode="RGB")
        from core import make_views
        views = torch.stack([self.preprocess(im) for im in make_views(image)])
        if self.resnet_transform is None:
            return idx, int(self.labels[idx]), views
        return idx, int(self.labels[idx]), views, self.resnet_transform(image)


def load_clean(dataset, clean_root, download):
    import torchvision.datasets as tvd
    klass = tvd.CIFAR10 if dataset == "cifar10" else tvd.CIFAR100
    try:
        return klass(root=str(clean_root), train=False, download=download)
    except (RuntimeError, FileNotFoundError, OSError) as err:
        print(f"WARNING: clean {dataset} test data unavailable ({err}).")
        print("         Skipping clean baseline and clean-to-corrupt accuracy drops.")
        print("         Re-run with --download-clean for these metrics.")
        return None


def optional_resnet(checkpoint_path, dataset, device):
    if not checkpoint_path:
        return None, None
    import torchvision.models as models
    from torchvision import transforms
    n_classes = len(class_names_for(dataset))
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if ckpt.get("dataset") != dataset:
        raise ValueError(f"ResNet checkpoint was trained for {ckpt.get('dataset')}; requested {dataset}")
    net = models.resnet18(weights=None)
    net.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = torch.nn.Identity()
    net.fc = torch.nn.Linear(net.fc.in_features, n_classes)
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval().requires_grad_(False)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465) if dataset == "cifar10" else (0.5071, 0.4867, 0.4408),
                             (0.2470, 0.2435, 0.2616) if dataset == "cifar10" else (0.2675, 0.2565, 0.2761)),
    ])
    return net, transform


@torch.inference_mode()
def evaluate_condition(ds, clip, args, dataset_name, corruption, severity, resnet=None):
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=clip.device.type == "cuda")
    rows = []
    sample_batch = None
    sync(clip.device)
    t0 = time.perf_counter()
    for item in loader:
        if len(item) == 4:
            idx, labels, views, resnet_images = item
        else:
            idx, labels, views = item
            resnet_images = None
        if sample_batch is None:
            sample_batch = views.clone()
        probabilities = clip.class_probabilities(views, args.class_temperature).float()
        predictions, weights, entropies, weighted_probs, equal_probs = predicted_class_indices(probabilities, args.tau)
        if resnet is not None:
            if resnet_images is None:
                raise AssertionError("ResNet images not returned")
            predictions["resnet18"] = resnet(resnet_images.to(clip.device)).argmax(dim=1)
        predicted = {method: pred.detach().cpu().numpy() for method, pred in predictions.items()}
        weights_np = weights.detach().cpu().numpy()
        entropies_np = entropies.detach().cpu().numpy()
        labs = labels.numpy(); ids = idx.numpy()
        for k in range(len(labs)):
            record = {
                "dataset": dataset_name, "corruption": corruption, "severity": severity,
                "family": CORRUPTION_FAMILIES.get(corruption, "clean"),
                "image_id": int(ids[k]), "label": int(labs[k]),
            }
            for method, val in predicted.items():
                record[f"pred_{method}"] = int(val[k])
                record[f"correct_{method}"] = int(val[k] == labs[k])
            for j, view in enumerate(("original", "autocontrast", "median")):
                record[f"entropy_{view}"] = float(entropies_np[k, j])
                record[f"weight_{view}"] = float(weights_np[k, j])
            rows.append(record)
    sync(clip.device)
    seconds = time.perf_counter() - t0
    return pd.DataFrame(rows), {"dataset": dataset_name, "corruption": corruption,
                                "severity": severity, "image_count": len(ds),
                                "multiview_e2e_seconds": round(seconds, 4),
                                "multiview_e2e_images_per_sec": round(len(ds) / seconds, 3)}, sample_batch


def bench_forward_only(clip, batch, class_temperature=1.0, repetitions=3):
    single = batch[:, 0].to(clip.device)
    multi = batch.to(clip.device)
    def measure(callable_fn):
        times = []
        callable_fn(); sync(clip.device)
        for _ in range(repetitions):
            sync(clip.device); start = time.perf_counter()
            callable_fn(); sync(clip.device)
            times.append(time.perf_counter() - start)
        return float(np.median(times))
    a = measure(lambda: clip.original_probabilities(single, class_temperature))
    b = measure(lambda: clip.class_probabilities(multi, class_temperature))
    return {"batch_size": len(batch),
            "original_forward_sec": round(a, 5),
            "three_views_forward_sec": round(b, 5),
            "original_images_per_sec_encoder_only": round(len(batch)/a, 2),
            "three_views_images_per_sec_encoder_only": round(len(batch)/b, 2)}


def summarize(predictions, outdir):
    accuracy_cols = [col for col in predictions if col.startswith("correct_")]
    id_cols = ["dataset", "corruption", "severity", "family", "image_id", "label"]
    long = predictions[id_cols + accuracy_cols].melt(id_vars=id_cols,
             value_vars=accuracy_cols, var_name="method", value_name="correct")
    long["method"] = long["method"].str.replace("^correct_", "", regex=True)
    corrupted = long[long.corruption != "clean"]
    clean = long[long.corruption == "clean"]
    tables = {}
    specs = {
        "summary_corrupted": (corrupted, ["dataset", "method"]),
        "by_corruption_and_severity": (corrupted, ["dataset", "corruption", "severity", "method"]),
        "by_corruption": (corrupted, ["dataset", "corruption", "family", "method"]),
        "by_severity": (corrupted, ["dataset", "severity", "method"]),
        "clean_accuracy": (clean, ["dataset", "method"]),
    }
    for name, (frame, keys) in specs.items():
        if len(frame):
            tbl = frame.groupby(keys, as_index=False).agg(accuracy=("correct", "mean"), n=("correct", "size"))
            tbl["accuracy_percent"] = (tbl.accuracy * 100).round(3)
        else:
            tbl = pd.DataFrame(columns=keys + ["accuracy", "n", "accuracy_percent"])
        tbl.to_csv(outdir / f"{name}.csv", index=False)
        tables[name] = tbl
    if len(tables["clean_accuracy"]) and len(tables["summary_corrupted"]):
        a = tables["summary_corrupted"]
        b = tables["clean_accuracy"][["dataset", "method", "accuracy_percent"]]
        merged = a.merge(b, on=["dataset", "method"], suffixes=("_corrupted", "_clean"))
        merged["accuracy_drop_pp"] = (merged.accuracy_percent_clean - merged.accuracy_percent_corrupted).round(3)
        merged.to_csv(outdir / "accuracy_drop_vs_clean.csv", index=False)
    try:
        from plot_results import create_plots
        create_plots(tables, outdir)
    except Exception as exc:
        print(f"WARNING: chart rendering failed: {exc}")
    return tables


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "both"], default="cifar10")
    p.add_argument("--data-root", default="data", help="Directory containing extracted CIFAR-C datasets")
    p.add_argument("--cifar10c-dir", default=None)
    p.add_argument("--cifar100c-dir", default=None)
    p.add_argument("--clean-root", default="data/clean", help="Directory for torchvision clean CIFAR test files")
    p.add_argument("--download-clean", action="store_true", help="Download clean CIFAR test set (about 160 MB)")
    p.add_argument("--corruptions", nargs="+", default=["fog", "gaussian_noise", "defocus_blur"],
                   choices=list(CORRUPTIONS), help="Use all 15 names for the complete benchmark")
    p.add_argument("--severities", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--images-per-severity", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=0, help="Windows users should start with 0")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--model", default="ViT-B-32-quickgelu")
    p.add_argument("--pretrained", default="openai")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--class-temperature", type=float, default=1.0,
                   help="Scaling of CLIP logits before class softmax; fixed at 1 in original proposal")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resnet-checkpoint", default=None, help="Optional trained ResNet-18 checkpoint (one dataset at a time)")
    p.add_argument("--output", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    if args.tau <= 0 or args.class_temperature <= 0:
        raise SystemExit("--tau and --class-temperature must be > 0")
    if not args.severities or any(s not in (1,2,3,4,5) for s in args.severities):
        raise SystemExit("--severities must contain numbers from 1 to 5")
    if not 1 <= args.images_per_severity <= 10000:
        raise SystemExit("--images-per-severity must be between 1 and 10000")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >=1")
    if args.dataset == "both" and args.resnet_checkpoint:
        raise SystemExit("Use --resnet-checkpoint with a single dataset, not --dataset both")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    datasets_to_run = ["cifar10", "cifar100"] if args.dataset == "both" else [args.dataset]
    all_predictions, all_speeds, bench_rows = [], [], []
    for name in datasets_to_run:
        data_root = getattr(args, "cifar10c_dir" if name == "cifar10" else "cifar100c_dir")
        data_root = Path(data_root or args.data_root)
        if not (data_root / "labels.npy").exists():
            data_root = data_root / ("CIFAR-10-C" if name == "cifar10" else "CIFAR-100-C")
        try:
            data_root = find_c_root(data_root)
        except FileNotFoundError as exc:
            raise SystemExit(f"{exc}\nDownload from the official Zenodo links in README.md") from exc
        print(f"\n=== {name.upper()} from {data_root} ===", flush=True)
        labels = load_cifar_c_labels(data_root)
        classes = class_names_for(name)
        if labels.min() < 0 or labels.max() >= len(classes):
            raise SystemExit("Class labels outside expected range; check dataset folder")
        chosen = stratified_indices(labels, args.images_per_severity, args.seed)
        clip = FrozenCLIP.load(classes, args.model, args.pretrained, args.device)
        resnet, resnet_transform = optional_resnet(args.resnet_checkpoint, name, clip.device)
        first_batch = None
        clean = load_clean(name, args.clean_root, args.download_clean)
        if clean is not None:
            clean_labels = np.asarray(clean.targets)
            if not np.array_equal(clean_labels, labels):
                raise SystemExit("Clean and corrupted CIFAR labels don't align: refusing invalid comparison")
            ds = ViewsDataset(clean.data, chosen, labels, clip.preprocess,
                              resnet_transform=resnet_transform)
            results, speed, sample_batch = evaluate_condition(ds, clip, args, name, "clean", 0, resnet)
            all_predictions.append(results); all_speeds.append(speed)
            first_batch = sample_batch
            print(f"clean: {len(results)} images", flush=True)
        for corruption in args.corruptions:
            arr = open_corruption(data_root, corruption)
            for severity in args.severities:
                ds = ViewsDataset(arr, chosen, labels, clip.preprocess,
                                  offset=(severity - 1) * 10000,
                                  resnet_transform=resnet_transform)
                results, speed, sample_batch = evaluate_condition(ds, clip, args, name, corruption, severity, resnet)
                all_predictions.append(results); all_speeds.append(speed)
                if first_batch is None:
                    first_batch = sample_batch
                baseline_acc = results.correct_original.mean() * 100
                weighted_acc = results.correct_entropy_weighted.mean() * 100
                print(f"{corruption:20s} severity {severity}: original={baseline_acc:5.1f}%, "
                      f"entropy-weighted={weighted_acc:5.1f}%", flush=True)
        if first_batch is not None:
            b = bench_forward_only(clip, first_batch, args.class_temperature)
            b["dataset"] = name
            bench_rows.append(b)
        del clip, resnet
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not all_predictions:
        raise SystemExit("No data processed")
    preds = pd.concat(all_predictions, ignore_index=True)
    preds.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(all_speeds).to_csv(output / "throughput_by_condition.csv", index=False)
    pd.DataFrame(bench_rows).to_csv(output / "encoder_only_speed.csv", index=False)
    tables = summarize(preds, output)
    print("\nCORRUPTED IMAGE ACCURACY (%):")
    print(tables["summary_corrupted"][["dataset", "method", "accuracy_percent", "n"]].to_string(index=False))
    print(f"\nSaved outputs to {output.resolve()}")
    print("CAUTION: Results reflect the selected subset and experimental protocol, not benchmark SOTA.")


if __name__ == "__main__":
    main()