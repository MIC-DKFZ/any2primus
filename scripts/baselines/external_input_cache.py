"""Small, validated reader for materialized external-model inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class InputCache:
    def __init__(self, root: Path, model: str, preprocessing_id: str | None = None):
        self.root = root
        self.metadata = json.loads((root / "metadata.json").read_text())
        if self.metadata.get("model") != model:
            raise ValueError(f"input cache at {root} is for {self.metadata.get('model')}, not {model}")
        if preprocessing_id is not None and self.metadata.get("preprocessing_id") != preprocessing_id:
            raise ValueError(
                f"input cache at {root} has preprocessing "
                f"{self.metadata.get('preprocessing_id')!r}, expected {preprocessing_id!r}"
            )
        if self.metadata.get("dtype") != "float16":
            raise ValueError(f"unsupported input-cache dtype: {self.metadata.get('dtype')}")
        self.shape = tuple(int(value) for value in self.metadata["shape"])
        self.files = self.metadata["files"]

    def validate_items(self, items: list[dict]) -> None:
        missing = [item["filename"] for item in items if item["filename"] not in self.files]
        if missing:
            raise ValueError(f"input cache misses {len(missing)} requested cases, e.g. {missing[0]}")

    def load(self, filename: str) -> torch.Tensor:
        array = np.load(self.root / self.files[filename], mmap_mode="r")
        if array.dtype != np.float16 or tuple(array.shape) != self.shape:
            raise RuntimeError(f"corrupt cached input for {filename}: {array.dtype} {tuple(array.shape)}")
        # Copy before pinning/collating: numpy memmaps are read-only and their
        # backing file needs to be released promptly in worker processes.
        return torch.from_numpy(np.array(array, copy=True))
