"""Deterministic synthetic samples and an image-only ScienceQA adapter."""

from dataclasses import dataclass
from io import BytesIO
from itertools import islice

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor


@dataclass(frozen=True)
class Example:
    id: str
    image: Image.Image
    question: str
    choices: tuple[str, ...]
    answer: int


def samples(config, split, limit):
    if limit < 1:
        raise ValueError("Sample limit must be positive")
    if config.get("tiny"):
        offsets = {"train": 0, "calibration": 1000, "validation": 2000, "test": 3000}
        for index in range(limit):
            key = index + offsets[split]
            target = index % 2
            color = 160 + (key * 7 % 96)
            rgb = (color, 10, 10) if target == 0 else (10, 10, color)
            yield Example(
                f"synthetic-{key}",
                Image.new("RGB", (16, 16), rgb),
                "What color is the image?",
                ("red", "blue"),
                target,
            )
        return
    if config.get("dataset", "scienceqa") != "scienceqa":
        raise ValueError("The implemented public adapter is ScienceQA")
    datasets_split = {
        "train": "train",
        "calibration": "train",
        "validation": "validation",
        "test": "test",
    }[split]
    repo = "derek-thomas/ScienceQA"
    revision = config.get("dataset_revision")
    if config.get("dataset_streaming", True):
        data = load_dataset(
            repo, split=datasets_split, streaming=True, revision=revision
        )
    else:
        from huggingface_hub import HfApi, hf_hub_download
        from pyarrow.parquet import ParquetFile

        paths = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
        shards = sorted(
            p
            for p in paths
            if p.startswith(f"data/{datasets_split}-") and p.endswith(".parquet")
        )
        if not shards:
            raise ValueError(f"No ScienceQA shards found for {datasets_split}")

        def records():
            for shard in shards:
                path = hf_hub_download(
                    repo, shard, repo_type="dataset", revision=revision
                )
                for batch in ParquetFile(path).iter_batches(
                    batch_size=64,
                    columns=["image", "question", "choices", "answer"],
                ):
                    for row in batch.to_pylist():
                        image = row["image"]
                        if image is not None:
                            row["image"] = Image.open(BytesIO(image["bytes"])).convert(
                                "RGB"
                            )
                        yield row

        data = records()
    seed = config.get("seed", 42)
    candidates = (
        Example(
            f"scienceqa-{datasets_split}-{i}",
            row["image"].convert("RGB"),
            row["question"],
            tuple(row["choices"]),
            row["answer"],
        )
        for i, row in enumerate(data)
        if row["image"] is not None
        and (
            datasets_split != "train"
            or ((i + seed) % 10 == 0) == (split == "calibration")
        )
    )
    yield from islice(candidates, limit)


def encode_prompt(sample):
    choices = "\n".join(
        f"{chr(65 + i)}. {text}" for i, text in enumerate(sample.choices)
    )
    return f"{sample.question}\n{choices}\nAnswer with the option letter only."


class Encoder:
    def __init__(self, config):
        self.tiny = config.get("tiny", False)
        self.context = config.get("synthetic_text_tokens", 12)
        if self.context < 2:
            raise ValueError("Synthetic text needs at least two tokens")
        if self.tiny:
            self.processor = Qwen2VLImageProcessor(
                patch_size=4,
                temporal_patch_size=2,
                merge_size=2,
                size={"shortest_edge": 256, "longest_edge": 256},
            )
            self.pad_id = 0
        else:
            self.processor = AutoProcessor.from_pretrained(
                config["model"],
                revision=config.get("model_revision"),
                trust_remote_code=False,
            )
            self.pad_id = self.processor.tokenizer.pad_token_id
            self.processor.image_processor.size["longest_edge"] = config.get(
                "max_image_pixels", 262144
            )

    def choices(self, sample):
        if self.tiny:
            return [20, 21]
        options = []
        for index in range(len(sample.choices)):
            token_ids = self.processor.tokenizer.encode(
                chr(65 + index), add_special_tokens=False
            )
            if len(token_ids) != 1:
                raise ValueError(
                    "Single-token ScienceQA options are required for this tokenizer"
                )
            options.append(token_ids[0])
        return options

    def prompt(self, sample):
        if self.tiny:
            pixels = self.processor(images=sample.image, return_tensors="pt")
            count = int(pixels["image_grid_thw"][0].prod()) // 4
            return {
                **pixels,
                "input_ids": torch.tensor(
                    [[1, 126, *([124] * count), 127, *([9] * self.context)]]
                ),
            }
        message = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample.image},
                    {"type": "text", "text": encode_prompt(sample)},
                ],
            }
        ]
        return dict(
            self.processor.apply_chat_template(
                message,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        )

    def training_batch(self, examples):
        inputs, targets, boundaries, pixels, grids = [], [], [], [], []
        for sample in examples:
            prompt = self.prompt(sample)
            ids = prompt["input_ids"][0]
            answer = self.choices(sample)[sample.answer]
            sequence = torch.cat((ids, ids.new_tensor([answer])))
            labels = torch.full_like(sequence, -100)
            labels[-1] = answer
            inputs.append(sequence)
            targets.append(labels)
            boundaries.append(ids.numel())
            pixels.append(prompt["pixel_values"])
            grids.append(prompt["image_grid_thw"])
        pad = torch.nn.utils.rnn.pad_sequence
        return {
            "input_ids": pad(inputs, batch_first=True, padding_value=self.pad_id),
            "labels": pad(targets, batch_first=True, padding_value=-100),
            "attention_mask": pad(
                [torch.ones_like(ids) for ids in inputs], batch_first=True
            ),
            "pixel_values": torch.cat(pixels),
            "image_grid_thw": torch.cat(grids),
            "boundaries": torch.tensor(boundaries),
        }
