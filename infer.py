"""Run inference from a checkpoint."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

import numpy as np
import torch

from fixture import load_fixture
from benchmarks._device import Sampler, memory_stats, reset_peak_memory_stats, synchronize
from bench_core import TOKEN_BINS, TOKEN_START, ModelInput, build_model, decode_values, encode_values
from bench_core.identities import public_seed
from runtime import add_device_args, atomic_output, file_sha256, resolve_device
from model_config import PARAMETERS, settings


def unmask_schedule(steps, feature_dim, device):
    if steps <= 0:
        raise ValueError("--steps must be positive")
    if steps >= feature_dim:
        schedule = torch.zeros(steps, dtype=torch.long, device=device)
        schedule[:feature_dim] = 1
        return schedule
    times = torch.cos(torch.linspace(0, math.pi / 2, steps + 1, device=device)).clamp(0, 1)
    fractions = times[:-1] - times[1:]
    ideal = (fractions / fractions.sum()) * feature_dim
    schedule = ideal.floor().long()
    remainder = int(feature_dim - schedule.sum())
    if remainder:
        schedule[(ideal - schedule.float()).topk(remainder).indices] += 1
    empty = schedule == 0
    deficit = int(empty.sum())
    schedule[empty] = 1
    for _ in range(deficit):
        source = torch.where(schedule == schedule.max())[0][0]
        schedule[source] -= 1
    if int(schedule.sum()) != feature_dim or not torch.all(schedule >= 1):
        raise RuntimeError("Invalid step allocation")
    return schedule


def group_seed(seed, target, group, group_size):
    return public_seed("cluster-sampling", seed, 0, "dummy", target, group, group_size)


def sample_tokens(logits, uniform):
    gumbel = -torch.log(-torch.log(uniform.clamp_min(torch.finfo(torch.float64).tiny)))
    return (logits + gumbel).argmax(dim=-1) + TOKEN_START


@torch.no_grad()
def sample_group(model, base_values, target, *, device, steps, precision, seed):
    layout = model.layout
    samples = layout.group_size
    if model.training or base_values.shape != (samples, layout.feature_dim):
        raise ValueError("Check evaluation mode and input shape")
    base_ids = torch.as_tensor(encode_values(base_values).astype(np.int64), device=device)
    y = torch.full((samples, layout.block_size), layout.eos, dtype=torch.long, device=device)
    y[:, :layout.prefix] = torch.as_tensor(layout.prefix_tokens(target), device=device)
    feature_span = slice(layout.prefix, layout.seq_length)
    y[:, feature_span] = layout.mask_token
    group_ids = torch.zeros(samples, dtype=torch.long, device=device)
    metadata = {
        "base_token_ids": base_ids,
        "base_available": torch.ones_like(base_ids, dtype=torch.bool),
        "set_id": group_ids,
        "source_group_id": group_ids.clone(),
    }
    rng = torch.Generator(device=y.device).manual_seed(seed)
    lookup = torch.empty_like(y)
    schedule = unmask_schedule(steps, layout.feature_dim, device)
    for budget in schedule:
        selected = y == layout.mask_token
        if not selected.any():
            break
        amp = torch.autocast(y.device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
        with amp:
            output = model(ModelInput(y, {**metadata, "mask_indices": selected}))
        n_masked = int(selected.sum())
        if (output.metadata.get("layout_sha256") != layout.sha256
                or not output.metadata.get("is_logits_masked_only")
                or output.logits.shape != (n_masked, TOKEN_BINS)
                or output.logits.device != y.device):
            raise RuntimeError("Output layout or device mismatch")
        expected_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        if output.logits.dtype != expected_dtype:
            raise RuntimeError(f"Requested {precision}, got {output.logits.dtype}")
        if not torch.isfinite(output.logits).all():
            raise FloatingPointError("Nonfinite logits")

        k = int(budget)
        scores = torch.rand(y.shape, device=device, dtype=torch.float32, generator=rng)
        scores.masked_fill_(~selected, -1.)
        columns = scores.topk(k, dim=-1).indices
        rows = torch.arange(samples, device=device)[:, None].expand(samples, k)
        lookup[selected] = torch.arange(n_masked, device=device)
        logits = output.logits[lookup[rows, columns].reshape(-1)].double()
        uniform = torch.rand(logits.shape, dtype=torch.float64, device=device, generator=rng)
        tokens = sample_tokens(logits, uniform)
        y[rows, columns] = tokens.reshape(samples, k)
    if torch.any(y[:, feature_span] == layout.mask_token):
        raise RuntimeError("Incomplete prediction")
    return decode_values(y[:, feature_span].cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/checkpoint.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/fixture.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/predictions.npz"))
    parser.add_argument("--steps", type=int, default=4, help="Inference steps")
    parser.add_argument("--seed", type=int, default=3407)
    add_device_args(parser)
    args = parser.parse_args()
    if args.output.resolve() in {args.checkpoint.resolve(), args.data.resolve()}:
        parser.error("The output path must differ from the checkpoint and fixture")
    device = resolve_device(args.device, args.plugin)
    reset_peak_memory_stats(device)
    with Sampler(args.smi_cmd) as sampler:
        binding, shape = infer(args, device)
        synchronize(device)
    print(json.dumps({"stage": "inference", "shape": shape, "output": str(args.output),
                      "telemetry": sampler.samples, **memory_stats(device), **binding}))


def infer(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data_sha = file_sha256(args.data)
    if checkpoint["data_sha256"] != data_sha:
        raise ValueError("Fixture SHA-256 differs from the training checkpoint")
    expected_settings = settings()
    recorded = dict(checkpoint["model_settings"])
    if isinstance(recorded.get("attention_axes"), tuple):
        recorded["attention_axes"] = list(recorded["attention_axes"])
    if recorded != expected_settings:
        raise ValueError("Checkpoint settings mismatch")
    if checkpoint.get("parameters", PARAMETERS) != PARAMETERS:
        raise ValueError("Checkpoint parameters mismatch")
    model = build_model(expected_settings)
    model.load_state_dict(checkpoint["ema"], strict=True)
    model.to(device).eval()
    actual_device = str(next(model.parameters()).device)
    fixture = load_fixture(args.data)
    base_values = fixture["eval_base"]
    targets = fixture["cond_ids"]
    group_size = model.layout.group_size
    if (base_values.ndim != 2 or not len(base_values) or len(base_values) % group_size
            or base_values.shape[1] != model.layout.feature_dim):
        raise ValueError("Invalid eval_base shape")
    values = []
    for target in targets.tolist():
        groups = []
        for index, start in enumerate(range(0, len(base_values), group_size)):
            groups.append(sample_group(model, base_values[start:start + group_size], target,
                                       device=device, precision=args.precision, steps=args.steps,
                                       seed=group_seed(args.seed, target, index, group_size)))
        values.append(np.concatenate(groups))
    values = np.stack(values)
    binding = dict(checkpoint_step=int(checkpoint["step"]), data_sha256=data_sha,
                   checkpoint_sha256=file_sha256(args.checkpoint), weights="ema-0.05",
                   device=actual_device, precision=args.precision, steps=args.steps, seed=args.seed)
    with atomic_output(args.output) as stream:
        np.savez_compressed(stream, values=values, cond_ids=targets, **binding)
    return binding, list(values.shape)


if __name__ == "__main__":
    main()
