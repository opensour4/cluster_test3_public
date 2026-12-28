"""Shared runtime utilities."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def add_device_args(parser):
    parser.add_argument("--device", default="cpu", help="Registered PyTorch device or device:index")
    parser.add_argument("--plugin", help="Device module to import before selecting the device")
    parser.add_argument("--backend", help="Collective backend for distributed execution")
    parser.add_argument("--smi-cmd", default=os.getenv("BENCH_SMI_CMD"), help="Optional telemetry command")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")


def device_spec(name, plugin=None):
    """Resolve a device without allocating tensors."""
    if plugin:
        importlib.import_module(plugin)
    requested = torch.device(name)
    if requested.type == "meta":
        raise ValueError("A device with storage is required")
    return requested


def resolve_device(name, plugin=None, local_rank=None):
    requested = device_spec(name, plugin)
    if local_rank is not None and requested.type != "cpu":
        if requested.index is not None:
            raise ValueError("Use a device type without an index with torchrun")
        requested = torch.device(requested.type, local_rank)
    if requested.type == "cpu":
        requested = torch.device("cpu")
    if requested.type != "cpu":
        backend = getattr(torch, requested.type, None)
        if requested.index is not None and hasattr(backend, "set_device"):
            backend.set_device(requested.index)
    probe = torch.ones(1, device=requested)
    if probe.device.type != requested.type or (requested.index is not None and probe.device != requested):
        raise RuntimeError(f"Requested {requested}, tensor was allocated on {probe.device}")
    return probe.device


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as temp:
        try:
            yield temp
            temp.flush()
            temp.close()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def write_json(path, value):
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with atomic_output(path) as stream:
        stream.write(payload.encode())


def timing_summary(seconds, global_samples, world, cfg=None, *, window_seconds):
    """Compute rates over the full window and quantiles over steps."""
    import numpy as np
    from model_config import FEATURE_DIM, dense_model_flops_per_update
    if (not len(seconds) or not np.isfinite(window_seconds) or window_seconds <= 0
            or np.any(np.asarray(seconds) <= 0) or not np.isfinite(seconds).all() or world < 1):
        raise ValueError("Expected positive finite durations and world size")
    mean = window_seconds / len(seconds)
    rate = global_samples / mean
    throughput = dense_model_flops_per_update(global_samples, cfg) / mean / 1e12
    half = len(seconds) // 2
    drift = 100 * (np.mean(seconds[-half:]) / np.mean(seconds[:half]) - 1) if half else None
    return dict(steady_steps=len(seconds), window_seconds=window_seconds, mean_step_s=mean,
                median_step_s=float(np.median(seconds)), p90_step_s=float(np.percentile(seconds, 90)),
                p95_step_s=float(np.percentile(seconds, 95)), min_step_s=min(seconds), max_step_s=max(seconds),
                step_cov_pct=float(100 * np.std(seconds) / np.mean(seconds)), half_drift_pct=drift,
                samples_per_sec=rate, tokens_per_sec=rate * FEATURE_DIM,
                effective_tflops_per_card=throughput / world, whole_system_tflops=throughput)
