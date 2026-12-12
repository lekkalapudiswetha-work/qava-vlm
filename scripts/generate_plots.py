"""Produce figures from measured trials and checkpoint logs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def save(figure, output, name):
    figure.savefig(output / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(figure)


def pareto(table):
    frontier = []
    best = -1.0
    for memory, accuracy in sorted(zip(table.cache_bytes, table.accuracy, strict=True)):
        if accuracy > best:
            frontier.append((memory / 1024, accuracy))
            best = accuracy
    return frontier


def measured(raw, output):
    table = pd.DataFrame(raw["summary"])
    table.to_csv(output / "summary.csv", index=False)
    mode = next(iter(raw["experiments"].values()))["mode"].replace("_", " ")
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for index, row in table.iterrows():
        color = f"C{index % 10}"
        for axis, x in zip(
            axes[:2], (row.cache_bytes / 1024, row.effective_bits), strict=True
        ):
            axis.scatter(x, row.accuracy, label=row.strategy, color=color)
        axes[2].barh(row.strategy, row.tokens_per_second, color=color)
    frontier = pareto(table)
    axes[0].plot(
        *zip(*frontier, strict=True),
        linestyle="--",
        marker="x",
        color="black",
        label="Pareto frontier",
    )
    axes[0].set(
        xlabel="Persistent cache (KiB)",
        ylabel="Constrained choice accuracy",
        ylim=(-0.05, 1.05),
    )
    axes[1].set(xlabel="Effective bits per element", ylim=(-0.05, 1.05))
    axes[2].set(xlabel="Generated tokens / second")
    axes[0].legend(fontsize=7, ncols=2)
    figure.suptitle(f"QAVA-VLM · {mode} · {int(table.examples.max())} examples")
    save(figure, output, "accuracy-storage-throughput")

    sensitivity = pd.DataFrame(raw["sensitivity"])
    if not sensitivity.empty:
        grouped = sensitivity.groupby(["layer", "side", "head"])[
            ["nmse2", "nmse4"]
        ].mean()
        values = grouped.unstack(["side", "head"])
        figure, axes = plt.subplots(1, 2, figsize=(8.8, 4.2), layout="constrained")
        matrix = (values["nmse2"] - values["nmse4"]).to_numpy()
        image = axes[0].imshow(matrix, aspect="auto", cmap="viridis")
        figure.colorbar(image, ax=axes[0], label="INT2 NMSE − INT4 NMSE")
        axes[0].set(
            xlabel="K heads followed by V heads",
            ylabel="Layer",
            title="Calibration sensitivity",
        )
        axes[1].boxplot(
            [sensitivity["nmse2"], sensitivity["nmse4"]], tick_labels=["INT2", "INT4"]
        )
        axes[1].set(
            ylabel="Normalized reconstruction MSE",
            title="Measured reconstruction error",
        )
        save(figure, output, "sensitivity-and-error")
    policy = raw["experiments"].get("modality", raw["experiments"].get("adaptive"))
    if policy:
        widths = np.array(policy["policy"])
        figure, axes = plt.subplots(
            1, 3, figsize=(9.4, 3.4), sharey=True, layout="constrained"
        )
        for index, region in enumerate(("Text", "Visual", "Generated")):
            image = axes[index].imshow(
                widths[..., index].reshape(widths.shape[0], -1),
                aspect="auto",
                vmin=2,
                vmax=4,
                cmap="cividis",
            )
            axes[index].set(xlabel="K heads followed by V heads", title=region)
        axes[0].set_ylabel("Layer")
        figure.colorbar(image, ax=axes, label="Bit width", ticks=[2, 4])
        save(figure, output, "precision-policy")


def context_plot(paths, output):
    rows = []
    for path in paths:
        artifact = json.loads(path.read_text())
        for name, result in artifact["experiments"].items():
            for trial in result["trials"]:
                rows.append({"strategy": name, **trial})
    values = pd.DataFrame(rows)
    if values.empty:
        return
    figure, axis = plt.subplots(layout="constrained")
    metric = (
        "gpu_peak_allocated_bytes"
        if values.gpu_peak_allocated_bytes.notna().any()
        else "cache_bytes"
    )
    means = values.groupby(["strategy", "cache_tokens"])[metric].median()
    for name, series in means.groupby(level="strategy"):
        axis.plot(
            series.index.get_level_values("cache_tokens"),
            series / 1024,
            marker="o",
            label=name,
        )
    ylabel = (
        "Peak GPU allocated memory (KiB)"
        if metric.startswith("gpu")
        else "Persistent KV storage (KiB)"
    )
    axis.set(xlabel="Cached sequence length (tokens)", ylabel=ylabel)
    axis.legend(fontsize=8)
    save(figure, output, "memory-context")


def losses(paths, output):
    figure, axis = plt.subplots(layout="constrained")
    for path in paths:
        data = json.loads(path.read_text())
        name = "QAT LoRA" if data["qat"] else "Dense LoRA"
        steps = [record["epoch"] for record in data["history"]]
        for field, style in ("train_loss", "-"), ("validation_loss", "--"):
            axis.plot(
                steps,
                [record[field] for record in data["history"]],
                style,
                marker="o",
                label=f"{name} · {field.replace('_loss', '')}",
            )
    axis.set(
        xlabel="Epoch",
        ylabel="Answer-token cross-entropy",
        xticks=steps,
        title="Tiny Qwen3-VL · synthetic color-choice training",
    )
    axis.legend()
    save(figure, output, "training-loss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training", type=Path, action="append", default=[])
    parser.add_argument("--context", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    measured(json.loads(args.raw.read_text()), args.out)
    if args.training:
        losses(args.training, args.out)
    if args.context:
        context_plot(args.context, args.out)


if __name__ == "__main__":
    main()
