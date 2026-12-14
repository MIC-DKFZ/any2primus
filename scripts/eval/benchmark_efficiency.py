#!/usr/bin/env python3
"""Reproducible encoder/preprocessing deployment benchmark for the paper."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import yaml
from torch.profiler import ProfilerActivity, profile

from any2primus.distill import build_student
from any2primus.model import build_clip_model


def percentile(values, q):
    values = sorted(values)
    return values[min(int(round(q * (len(values) - 1))), len(values) - 1)]


def load_encoder(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if args.model == "student":
        shape = tuple(int(v) for v in args.input_shape.split(","))
        model = build_student(checkpoint.get("student", "primus_v3s"), input_shape=shape)
        model.load_state_dict(checkpoint["model"])
        return model.to(device).eval(), lambda m, x: m.encode(x), (1, *shape)
    cfg = yaml.safe_load(args.config.read_text())
    model = build_clip_model(cfg["model"], img_size=cfg["dataset"]["img_size"])
    model.load_state_dict(checkpoint.get("model", checkpoint))
    slices = args.num_slices
    size = int(cfg["dataset"]["img_size"])
    return (
        model.image_tower.to(device).eval(),
        lambda m, x: m.encode_volume(x)[0],
        (slices, 3, size, size),
    )


def measure(model, forward, sample_shape, batch, repeats, warmup, device):
    x = torch.randn((batch, *sample_shape), device=device, dtype=torch.float16)
    model.half()
    with torch.inference_mode():
        for _ in range(warmup):
            forward(model, x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            forward(model, x)
            end.record()
            torch.cuda.synchronize()
            times.append(float(start.elapsed_time(end)))
    return {
        "batch_size": batch,
        "repeats": repeats,
        "latency_ms_median": statistics.median(times),
        "latency_ms_iqr": percentile(times, 0.75) - percentile(times, 0.25),
        "volumes_per_second": 1000.0 * batch / statistics.median(times),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    }


def profiler_reported_flops(model, forward, sample_shape, device):
    """Return PyTorch's operator-accounted FLOPs for one encoded volume.

    The profiler does not assign FLOPs to every custom/operator fusion, so the
    result is deliberately named ``profiler_reported`` rather than presented
    as an exact analytical count.  Unlike estimates derived from model names,
    this executes the exact checkpoint and requested input geometry.
    """
    sample = torch.randn((1, *sample_shape), device=device, dtype=torch.float16)
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with torch.inference_mode(), profile(activities=activities, with_flops=True) as prof:
        forward(model, sample)
        torch.cuda.synchronize()
    counted = int(sum(int(event.flops or 0) for event in prof.key_averages()))
    return counted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("teacher", "student"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--num-slices", type=int, default=96)
    parser.add_argument("--input-shape", default="160,160,160")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-batch-cap", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("deployment benchmark requires CUDA")
    if args.model == "teacher" and not args.config:
        parser.error("teacher requires --config")
    device = torch.device("cuda")
    model, forward, shape = load_encoder(args, device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    results = [measure(model, forward, shape, 1, args.repeats, args.warmup, device)]
    flops = profiler_reported_flops(model, forward, shape, device)
    batch = 2
    while batch <= args.max_batch_cap:
        try:
            trial = measure(model, forward, shape, batch, min(args.repeats, 30), 3, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
        results.append(trial)
        batch *= 2
    payload = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "checkpoint_size_bytes": args.checkpoint.stat().st_size,
        "parameter_count": parameters,
        "profiler_reported_flops_per_volume": flops,
        "profiler_reported_gflops_per_volume": flops / 1e9,
        "input_shape_per_volume": shape,
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "measurements": results,
        "throughput_optimal": max(results, key=lambda row: row["volumes_per_second"]),
        "note": (
            "encoder-only CUDA timing; preprocessing is intentionally reported separately. "
            "FLOPs are the subset assigned by PyTorch's operator profiler, not an analytical total."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
