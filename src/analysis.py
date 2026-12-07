"""Learning curves, paired comparisons, and accuracy-cost visualizations."""
from __future__ import annotations

import json
import numpy as np
import torch
from .data import Data
from .checkpoints import load_model
from .experiments import seed_dir, chosen_kd
from .selection import pareto_mask
from .results import collect_results


def analyze(cfg):
    import pandas as pd
    import matplotlib.pyplot as plt
    rows = collect_results(cfg)
    if not rows:
        raise RuntimeError("No experiments completed yet")
    frame = pd.DataFrame(rows)
    out = cfg.root / "analysis"
    out.mkdir(exist_ok=True)
    numeric = [c for c in ["val_top1", "val_top5", "parameters", "nonzero_parameters", "dense_macs", "serialized_bytes", "b1_median_ms", "b128_median_ms", "training_seconds"] if c in frame]
    summary = frame.groupby("id")[numeric].agg(["mean", "std", "count"])
    summary.to_csv(out / "summary.csv")  # pandas std uses sample ddof=1; n=1 gives NaN.
    test_path = cfg.root / "test-metrics.csv"
    if test_path.exists():
        tf = pd.read_csv(test_path)
        tf.groupby("id")[["test_top1", "test_top5"]].agg(["mean", "std", "count"]).to_csv(out / "test-summary.csv")
    else:
        tf = None
    accuracy_col = "test_top1" if tf is not None else "val_top1"
    comparison_frame = tf if tf is not None else frame
    pairs = [("student_ce", chosen_kd(cfg)["id"])] if (cfg.root / "kd-selection.json").exists() else []
    pairs += [("oneshot_90", "iterative_90"), ("oneshot_70", "hybrid_unstructured"), ("structured_50", "hybrid_structured"),
              ("teacher", "teacher_control"), ("student_ce_unstructured", "student_kd_unstructured"),
              ("student_ce_structured", "student_kd_structured"), ("student_ce_control", "student_kd_control")]
    pairs += [(f"student_{h}_control", f"student_{h}_{k}") for h in ["ce", "kd"] for k in ["unstructured", "structured"]]
    deltas = []
    for baseline, candidate in pairs:
        a = comparison_frame[comparison_frame.id == baseline].set_index("seed")[accuracy_col]
        b = comparison_frame[comparison_frame.id == candidate].set_index("seed")[accuracy_col]
        delta = (b - a).dropna()
        if len(delta):
            deltas.append(dict(baseline=baseline, candidate=candidate, metric=accuracy_col, n=len(delta),
                               mean_difference_pp=delta.mean(), sample_std_pp=delta.std(ddof=1)))
    pd.DataFrame(deltas).to_csv(out / "paired-differences.csv", index=False)
    tolerance = []
    for kind in ["unstructured", "structured"]:
        series = {}
        for history in ["ce", "kd"]:
            pruned = comparison_frame[comparison_frame.id == f"student_{history}_{kind}"].set_index("seed")[accuracy_col]
            control = comparison_frame[comparison_frame.id == f"student_{history}_control"].set_index("seed")[accuracy_col]
            series[history] = pruned - control
        delta = (series["kd"] - series["ce"]).dropna()
        if len(delta):
            tolerance.append(dict(kind=kind, metric=accuracy_col, n=len(delta), mean_difference_in_differences_pp=delta.mean(), sample_std_pp=delta.std(ddof=1),
                                  interpretation="positive means KD loses less accuracy than CE relative to its own extra-training control"))
    pd.DataFrame(tolerance).to_csv(out / "pruning-tolerance.csv", index=False)
    initial = frame[frame.seed == 11].copy()
    def save(name):
        if cfg.mode == "smoke":
            plt.gcf().suptitle("SYNTHETIC SMOKE TEST - NOT SCIENTIFIC RESULTS", fontsize=9)
        plt.tight_layout(); plt.savefig(out / name, dpi=160, bbox_inches="tight"); plt.close()
    # Accuracy versus eligible sparsity before and after recovery.
    plt.figure(figsize=(7, 4))
    for family in ["oneshot", "iterative"]:
        subset = frame[frame.family == family].copy()
        if not subset.empty:
            subset["target"] = subset.id.str.extract(r"_(\d+)$")[0].astype(int).values / 100
            aggregate = subset.groupby("target").val_top1.agg(["mean", "std"]).sort_index()
            plt.errorbar(aggregate.index, aggregate["mean"], yerr=aggregate["std"].fillna(0), fmt="o-", label=family + " recovered")
            if family == "oneshot":
                subset["immediate"] = [json.loads((cfg.root / f"seed{row.seed}" / row.id / "immediate.json").read_text())["top1"] for row in subset.itertuples()]
                pre = subset.groupby("target").immediate.agg(["mean", "std"]).sort_index()
                plt.errorbar(pre.index, pre["mean"], yerr=pre["std"].fillna(0), fmt="o--", label="one-shot immediate")
    plt.xlabel("Target eligible sparsity"); plt.ylabel("Validation top-1 (%)"); plt.legend()
    save("accuracy-sparsity.png")
    # Pruning round recovery trajectories, with actual pruning events.
    plt.figure(figsize=(7, 4))
    for path in (cfg.root / "seed11").glob("*90/history.json"):
        h = pd.DataFrame(json.loads(path.read_text()))
        epochs = h[h.event == "epoch"]
        plt.plot(epochs.epoch, epochs.val_top1, label=path.parent.name)
        events = h[h.event == "prune"]
        if len(events):
            plt.scatter(events.epoch, events.val_top1, marker="x")
    plt.xlabel("Recovery epoch"); plt.ylabel("Validation top-1 (%)"); plt.legend()
    save("recovery-curves.png")
    for name in ["oneshot_90", "iterative_90"]:
        path = cfg.root / "seed11" / name / "layers.json"
        if path.exists():
            layers = pd.DataFrame(json.loads(path.read_text()))
            plt.figure(figsize=(11, 4)); plt.bar(layers.layer, layers.sparsity)
            plt.xticks(rotation=90, fontsize=6); plt.ylabel("Layer eligible sparsity")
            save(f"layers-{name}.png")
    # KD hyperparameter heatmap (seed11 validation only).
    kd = initial[initial.family == "kd"].copy()
    if not kd.empty:
        kd["T"] = kd.id.str.extract(r"T(\d+)")[0].astype(int).values
        kd["alpha"] = kd.id.str.extract(r"a([\d.]+)")[0].astype(float).values
        grid = kd.pivot(index="alpha", columns="T", values="val_top1")
        plt.figure(figsize=(6, 4)); plt.imshow(grid.values, origin="lower", aspect="auto")
        plt.xticks(range(len(grid.columns)), grid.columns); plt.yticks(range(len(grid.index)), grid.index)
        for i in range(len(grid.index)):
            for j in range(len(grid.columns)):
                plt.text(j, i, f"{grid.iloc[i,j]:.2f}", ha="center", va="center", color="white")
        plt.xlabel("Temperature T"); plt.ylabel("KD weight alpha"); plt.colorbar(label="Validation top-1 (%)")
        save("kd-heatmap.png")
    # Learning curves for all configurations, CE and mixed KD loss labeled as objectives.
    for path in (cfg.root / "seed11").glob("*/history.json"):
        h = pd.DataFrame(json.loads(path.read_text()))
        h = h[h.event == "epoch"]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3))
        ax[0].plot(h.epoch, h.train_loss, label="Training objective (CE or CE+KD)")
        ax[0].plot(h.epoch, h.val_loss, label="Validation CE")
        ax[1].plot(h.epoch, h.train_top1, label="Train"); ax[1].plot(h.epoch, h.val_top1, label="Validation")
        ax[0].set_ylabel("Loss"); ax[1].set_ylabel("Top-1 (%)")
        for a in ax:
            a.set_xlabel("Epoch"); a.legend(fontsize=7)
        save(f"learning-{path.parent.name}.png")
    # Aggregate accuracy uncertainty across seeds; single runs have no error bar.
    if "dense_macs" in frame:
        for cost, xlabel, filename in [("b1_median_ms", "Measured batch-1 latency (ms)", "accuracy-latency.png"),
                                       ("serialized_bytes", "Serialized FP32 state dictionary (MiB)", "accuracy-size.png"),
                                       ("dense_macs", "Dense conv/linear MACs (G/image)", "accuracy-macs.png")]:
            points = frame.groupby("id").agg(accuracy=("val_top1", "mean"), uncertainty=("val_top1", "std"), cost=(cost, "mean"), cost_std=(cost, "std")).dropna(subset=["cost"])
            scale = 2 ** 20 if cost == "serialized_bytes" else 1e9 if cost == "dense_macs" else 1
            points["pareto"] = pareto_mask(points.accuracy, points.cost)
            points.to_csv(out / filename.replace(".png", "-pareto.csv"))
            plt.figure(figsize=(8, 5))
            plt.errorbar(points.cost / scale, points.accuracy, yerr=points.uncertainty.fillna(0), xerr=points.cost_std.fillna(0) / scale, fmt="o", alpha=.7)
            front = points[points.pareto].sort_values("cost")
            plt.plot(front.cost / scale, front.accuracy, "r.-", label="Pareto front")
            for name, r in front.iterrows():
                plt.annotate(name, (r.cost / scale, r.accuracy), fontsize=6)
            plt.xlabel(xlabel); plt.ylabel("Validation top-1 (%), mean +/- sample SD"); plt.legend()
            save(filename)
        # Relative compression and speedup compared with the same-seed teacher.
        ratios = frame.copy()
        for idx, row in ratios.iterrows():
            ref = frame[(frame.seed == row.seed) & (frame.id == "teacher")]
            if len(ref):
                r = ref.iloc[0]
                for dest, col in [("R_P", "parameters"), ("R_nz", "nonzero_parameters"), ("R_size", "serialized_bytes"), ("speedup_b1", "b1_median_ms"), ("speedup_b128", "b128_median_ms")]:
                    if col in frame and pd.notna(row[col]) and row[col] > 0:
                        ratios.loc[idx, dest] = r[col] / row[col]
        ratios.to_csv(out / "metrics-with-ratios.csv", index=False)
    return summary


@torch.inference_mode()
def probability_examples(cfg):
    """Three validation images, including a teacher error if one exists."""
    import matplotlib.pyplot as plt
    data = Data(cfg)
    teacher = load_model(seed_dir(cfg, "teacher") / "best.pt").to(cfg.torch_device).eval()
    student = load_model(seed_dir(cfg, chosen_kd(cfg)["id"]) / "best.pt").to(cfg.torch_device).eval()
    chosen, error_example = [], None
    offset = 0
    for x, y in data.loader():
        pt = teacher(x.to(cfg.torch_device)).softmax(1).cpu()
        ps = student(x.to(cfg.torch_device)).softmax(1).cpu()
        for i in range(len(y)):
            example = (offset + i, x[i], int(y[i]), pt[i], ps[i])
            if len(chosen) < 2:
                chosen.append(example)
            if pt[i].argmax().item() != y[i].item() and error_example is None:
                error_example = example
        offset += len(y)
        if len(chosen) == 2 and error_example is not None and error_example[0] not in [e[0] for e in chosen]:
            break
    if error_example is not None:
        if error_example[0] in [e[0] for e in chosen]:
            for i in range(len(data.val)):
                if i not in [e[0] for e in chosen]:
                    x, y = data.val[i]
                    pt = teacher(x[None].to(cfg.torch_device)).softmax(1)[0].cpu()
                    ps = student(x[None].to(cfg.torch_device)).softmax(1)[0].cpu()
                    chosen.append((i, x, int(y), pt, ps)); break
        else:
            chosen.append(error_example)
    else:
        print("No teacher error found in validation; report this explicitly.")
        x, y = data.val[2]
        chosen.append((2, x, int(y), teacher(x[None].to(cfg.torch_device)).softmax(1)[0].cpu(), student(x[None].to(cfg.torch_device)).softmax(1)[0].cpu()))
    out = cfg.root / "analysis"; out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    for row, (idx, x, y, pt, ps) in enumerate(chosen[:3]):
        image = x.permute(1, 2, 0).numpy()
        if cfg.mode == "full":
            stats = json.loads((cfg.root / "normalization.json").read_text())
            image = image * np.array(stats["std"]) + np.array(stats["mean"])
        axes[row, 0].imshow(np.clip(image, 0, 1)); axes[row, 0].axis("off")
        axes[row, 0].set_title(f"Val {idx}: {data.classes[y]}; teacher {'correct' if pt.argmax().item() == y else 'ERROR'}")
        axes[row, 1].plot(pt.numpy(), label="Teacher T=1"); axes[row, 1].plot(ps.numpy(), label="Student KD T=1")
        axes[row, 1].axvline(y, color="k", ls="--", label="True class")
        axes[row, 1].set_xlabel("Class index (all 100)"); axes[row, 1].set_ylabel("Probability"); axes[row, 1].legend()
    fig.tight_layout(); fig.savefig(out / "probability-examples.png", dpi=160); plt.close(fig)
    teacher.cpu(); student.cpu()
