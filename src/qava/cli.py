import argparse
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean, median

import torch
import transformers
import yaml
from peft import PeftModel

from .allocation import Policy, uniform
from .data import Encoder
from .experiment import calibrate, evaluate, make_policy
from .model import DEFAULT_MODEL, config_for, layout_for, layout_from_config, load_model
from .training import distributed_world, train


def config_from(path):
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected a YAML mapping")
    data.setdefault("model", DEFAULT_MODEL)
    data.setdefault("device", "cpu")
    data.setdefault("dtype", "float32")
    data.setdefault("seed", 42)
    torch.set_num_threads(data.get("threads", 2))
    torch.manual_seed(data["seed"])
    return data


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def summarize(result):
    rows = {}
    for strategy, record in result["experiments"].items():
        unique = {row["example"]: row["correct"] for row in record["trials"]}
        values = record["trials"]
        row = {
            "strategy": strategy,
            "examples": len(unique),
            "trials": len(values),
            "accuracy": sum(unique.values()) / len(unique),
        }
        for metric in (
            "cache_bytes",
            "metadata_bytes",
            "effective_bits",
            "compression_ratio",
            "prefill_seconds",
            "ttft_seconds",
            "decode_seconds_per_token",
            "tokens_per_second",
            "inference_seconds",
            "gpu_peak_allocated_bytes",
            "gpu_peak_reserved_bytes",
        ):
            available = [v[metric] for v in values if v[metric] is not None]
            row[metric] = (
                (
                    mean(available)
                    if metric.endswith("bytes") and not metric.startswith("gpu")
                    else median(available)
                )
                if available
                else None
            )
        rows[strategy] = row
    if "dense" in rows:
        baseline = rows["dense"]["accuracy"]
        for row in rows.values():
            row["absolute_accuracy_degradation"] = baseline - row["accuracy"]
            row["relative_accuracy_degradation"] = (
                (baseline - row["accuracy"]) / baseline if baseline else None
            )
    return list(rows.values())


def benchmark(config, model, encoder, device, strategies, adapters, output):
    calibration, split = (
        calibrate(model, config, encoder, device)
        if any(s in {"adaptive", "layer", "modality"} for s in strategies) or adapters
        else (None, [])
    )
    layout = layout_for(model)
    result = {
        "config": config,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "calibration_ids": split,
        "sensitivity": calibration.records() if calibration else [],
        "experiments": {},
    }

    def run(name, evaluation_model, policy, budget, dense=False, quanto_bits=None):
        print(f"Evaluating {name}", flush=True)
        record = evaluate(
            evaluation_model,
            config,
            encoder,
            device,
            policy,
            dense=dense,
            quanto_bits=quanto_bits,
        )
        result["experiments"][name] = {**record, "allocation_budget": budget}
        result["summary"] = summarize(result)
        write_json(output, result)

    for strategy in strategies:
        if strategy in {"quanto2", "quanto4"}:
            try:
                result["optimum_quanto"] = version("optimum-quanto")
            except PackageNotFoundError:
                raise SystemExit(
                    "Install the comparison extra with uv sync --locked --extra comparison."
                ) from None
            run(strategy, model, None, {}, quanto_bits=int(strategy[-1]))
            continue
        policy, budget = make_policy(strategy, layout, config, calibration)
        run(strategy, model, policy, budget, dense=strategy == "dense")

    tuned = None
    for item in adapters:
        name, checkpoint = item.split("=", maxsplit=1)
        if name in result["experiments"]:
            raise ValueError(f"Duplicate strategy {name}")
        directory = Path(checkpoint)
        if tuned is None:
            tuned = PeftModel.from_pretrained(
                model, directory / "adapter", adapter_name=name
            )
        else:
            tuned.load_adapter(directory / "adapter", adapter_name=name)
        tuned.set_adapter(name)
        tuned.eval()
        vision = directory / "vision.safetensors"
        if vision.exists():
            from safetensors.torch import load_file

            base_vision = {
                k: v.detach().cpu().clone()
                for k, v in model.model.visual.state_dict().items()
            }
            model.model.visual.load_state_dict(load_file(vision))
        policy, budget = make_policy("adaptive", layout, config, calibration)
        run(name, tuned, policy, budget)
        if vision.exists():
            model.model.visual.load_state_dict(base_vision)


def main():
    parser = argparse.ArgumentParser(prog="qava")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "calibrate", "benchmark", "train"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", type=Path, required=True)
        if name != "inspect":
            cmd.add_argument("--out", type=Path, required=True)
        if name == "calibrate":
            cmd.add_argument(
                "--strategy",
                choices=["adaptive", "random", "modality", "layer"],
                default="adaptive",
            )
        if name == "benchmark":
            cmd.add_argument(
                "--strategies",
                nargs="+",
                default=["dense", "int4", "int2", "random", "adaptive"],
            )
            cmd.add_argument(
                "--adapter", action="append", default=[], metavar="LABEL=CHECKPOINT"
            )
        if name == "train":
            cmd.add_argument(
                "--scheme", choices=["dense", "int2", "int4", "policy"], default="dense"
            )
            cmd.add_argument("--policy", type=Path)
            cmd.add_argument("--resume", type=str)
    args = parser.parse_args()
    config = config_from(args.config)
    device = torch.device(config["device"])
    if args.command == "train":
        if args.scheme == "policy":
            if args.policy is None:
                parser.error("--scheme policy requires --policy")
            policy = Policy.load(args.policy)
        elif args.scheme == "dense":
            policy = None
        else:
            text = config_for(config).get_text_config()
            policy = uniform(
                text.num_hidden_layers, text.num_key_value_heads, int(args.scheme[-1])
            )
        train(config, args.out, policy, args.resume)
        return

    if distributed_world() != 1:
        parser.error("Only training supports torchrun")
    if args.command == "inspect":
        layout = layout_from_config(config_for(config), getattr(torch, config["dtype"]))
        print(layout)
        print(
            f"Dense bytes per cached token per sequence: {layout.dense_bytes(1, 1):,}"
        )
        return
    model = load_model(config, device).eval()
    encoder = Encoder(config)
    if args.command == "calibrate":
        calibration, ids = calibrate(model, config, encoder, device)
        policy, budget = make_policy(
            args.strategy, layout_for(model), config, calibration
        )
        policy.save(args.out)
        write_json(
            args.out.with_suffix(".calibration.json"),
            {
                "config": config,
                "strategy": args.strategy,
                "calibration_ids": ids,
                "budget": budget,
                "sensitivity": calibration.records(),
            },
        )
    else:
        benchmark(
            config, model, encoder, device, args.strategies, args.adapter, args.out
        )


if __name__ == "__main__":
    main()
