"""Run paired configuration sweeps and persist one raw JSON per variant."""

import argparse
from pathlib import Path

import torch
import yaml

from qava.cli import benchmark, config_from
from qava.data import Encoder
from qava.model import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = config_from(args.config)
    variants = yaml.safe_load(args.grid.read_text())
    device = torch.device(base["device"])
    model = load_model(base, device).eval()
    for name, patch in variants.items():
        if Path(name).name != name:
            raise ValueError("Variant names must be simple filenames")
        patch = dict(patch)
        strategies = patch.pop("strategies")
        config = {**base, **patch}
        benchmark(
            config,
            model,
            Encoder(config),
            device,
            strategies,
            [],
            args.out / f"{name}.json",
        )


if __name__ == "__main__":
    main()
