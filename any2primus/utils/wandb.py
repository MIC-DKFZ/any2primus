"""Optional Weights & Biases logger (disabled by default unless WANDB_MODE is set)."""

from __future__ import annotations

import atexit
import contextlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _flatten_metrics(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten_metrics(value, name))
            continue
        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
            with contextlib.suppress(ValueError):
                value = value.item()
        if isinstance(value, (str, bytes, int, float, bool)):
            flattened[name] = value
    return flattened


def _config_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config_value(item) for item in value]
    return value


class WandbLogger:
    """Thin wrapper that keeps W&B optional (disabled unless ``WANDB_MODE`` is set)."""

    def __init__(
        self,
        *,
        out_dir: str | Path,
        config: Mapping[str, Any] | None = None,
        name: str | None = None,
        enabled: bool = True,
    ) -> None:
        self.run = None
        self._global_step = 0
        mode = os.environ.get("WANDB_MODE", "disabled")
        if not enabled or mode == "disabled":
            return

        try:
            import wandb
        except ModuleNotFoundError:
            return

        out_dir = Path(out_dir)
        self.run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "any2primus"),
            name=name or os.environ.get("WANDB_NAME") or out_dir.name,
            config=_config_value(config) if config is not None else None,
            dir=str(out_dir),
            resume="allow",
        )
        define_metric = getattr(self.run, "define_metric", None)
        if define_metric is not None:
            define_metric("global_step")
            define_metric("epoch")
            define_metric("train/*", step_metric="epoch")
            define_metric("val/*", step_metric="epoch")
            define_metric("train/step/*", step_metric="global_step")
        atexit.register(self.finish)

    def log(self, metrics: Mapping[str, Any], *, step: int | None = None) -> None:
        if self.run is None:
            return
        payload = _flatten_metrics(metrics)
        if payload:
            self.run.log(payload, step=step)

    def log_step(
        self,
        metrics: Mapping[str, Any],
        *,
        epoch: int | None = None,
        step: int | None = None,
    ) -> None:
        if self.run is None:
            return
        if step is None:
            self._global_step += 1
        else:
            self._global_step = max(self._global_step, int(step))
        payload = {"global_step": self._global_step, **dict(metrics)}
        if epoch is not None:
            payload["epoch"] = epoch
        self.run.log(_flatten_metrics(payload))

    def log_epoch(self, metrics: Mapping[str, Any], *, epoch: int) -> None:
        if self.run is None:
            return
        payload = {"epoch": epoch, "global_step": self._global_step, **dict(metrics)}
        self.run.log(_flatten_metrics(payload))

    def finish(self) -> None:
        if self.run is not None:
            with contextlib.suppress(FileNotFoundError):
                self.run.finish()
