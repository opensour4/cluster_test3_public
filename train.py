"""Run training on one or more devices."""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from fixture import load_fixture
from bench_core import (PowerFunctionEMA, MaskedCrossEntropy, SequenceBatch, build_model,
                      encode_values, make_diffusion, prepare_step)
from runtime import add_device_args, atomic_output, file_sha256, timing_summary, write_json
from benchmarks._device import (Sampler, clock, device_name, distributed, fence, gather_rows,
                                memory_stats, reset_peak_memory_stats, spread_pct, synchronize)
from data_loader import (FIXED_MASK_SCHEMA, HOLDOUT_SEED, TokenPack, move_batch, reindex,
                         sequence_batch)
from model_config import (GROUP_SIZE, DEFAULT_MICRO_GROUPS, SUPPORTED_MICRO_GROUPS, PARAMETERS,
                          default_accumulation, settings)


def batch_for_draw(data, layout, draw, seed, device, *, validation=False):
    if isinstance(data, TokenPack):
        return data.batch_for_draw(draw, seed, device, validation=validation)
    split = "eval" if validation else "train"
    n = layout.group_size
    rng = np.random.default_rng([seed, draw, int(validation)])
    base_index = len(data["cond_ids"])
    target_idx = int(rng.integers(base_index))
    if not validation and (draw == 0 or (draw > 1 and rng.random() < 0.1)):
        target_idx = base_index
    target = None if target_idx == base_index else data["cond_ids"][target_idx]
    base = data[f"{split}_base"]
    target_data = data[f"{split}_cond"][target_idx]
    b = encode_values(base[rng.choice(len(base), size=n, replace=False)])
    y = encode_values(target_data[rng.choice(len(target_data), size=n, replace=False)])
    return sequence_batch(layout, target, b, y, draw, device)


def training_batch(data, layout, first_draw, micro_groups, seed, device):
    groups = [batch_for_draw(data, layout, first_draw + offset, seed, device)
              for offset in range(micro_groups)]
    if len(groups) == 1:
        return groups[0]
    return SequenceBatch(
        torch.cat([group.token_ids for group in groups], dim=0),
        layout.prefix, layout.seq_length,
        {key: torch.cat([group.metadata[key] for group in groups], dim=0)
         for key in groups[0].metadata},
    )


def measure_batch(batch, world, accumulation, expected_groups):
    """Validate the batch and report local and global sizes."""
    ids = batch.token_ids
    set_ids = batch.metadata["set_id"]
    if ids.ndim != 2 or set_ids.shape != (ids.shape[0],) or ids.device != set_ids.device:
        raise RuntimeError("Batch ID shape or device mismatch")
    groups, values = torch.unique(set_ids, return_counts=True)
    micro_groups, micro_samples = groups.numel(), ids.shape[0]
    if micro_groups != expected_groups or not torch.all(values == GROUP_SIZE):
        raise RuntimeError("Inconsistent microbatch size")
    return dict(micro_groups_per_rank=micro_groups, micro_samples_per_rank=micro_samples,
                global_groups_per_update=micro_groups * world * accumulation,
                global_samples_per_update=micro_samples * world * accumulation)


def forward_loss(model, batch, diffusion, criterion, seed, device, precision):
    inputs, context = prepare_step(batch, diffusion, seed)
    return prepared_loss(model, inputs, context, criterion, device, precision)


def prepared_loss(model, inputs, context, criterion, device, precision):
    amp = torch.autocast(device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with amp:
        output = model(inputs)
        expected_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        if output.logits.device != device or output.logits.dtype != expected_dtype:
            raise RuntimeError(f"Expected {device}/{expected_dtype}, got {output.logits.device}/{output.logits.dtype}")
        loss = criterion.compute(context, output).loss
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    return loss


@torch.no_grad()
def evaluate_holdout(model, pack, diffusion, criterion, device, precision, rank=0, world=1, max_groups=None):
    """Evaluate each holdout batch once across all ranks."""
    total = pack.holdout_groups
    if max_groups is not None:
        total = min(total, max_groups)
    if total < 1:
        raise ValueError("Empty holdout")
    training = model.training
    model.eval()
    fence(device)
    start = clock()
    try:
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        for index in range(rank, total, world):
            batch = pack.holdout_batch(index, device)
            loss_sum += forward_loss(model, batch, diffusion, criterion, HOLDOUT_SEED, device, precision)
        if world > 1:
            dist.all_reduce(loss_sum)
        fence(device)
        elapsed = clock() - start
        seconds = max(row[0] for row in gather_rows([elapsed], device, world))
        return dict(holdout_loss=loss_sum.item() / total, holdout_samples=total * GROUP_SIZE,
                    holdout_conditions=(total - 1) // pack.groups_per_condition + 1,
                    holdout_seconds=seconds, fixed_mask_schema=FIXED_MASK_SCHEMA)
    finally:
        model.train(training)


PHASES = ("data_fetch_ms", "h2d_ms", "noise_prep_ms", "fwd_bwd_ms", "ddp_sync_ms",
          "clip_opt_ms", "ema_ms")


class Profile:
    """Time diagnostic steps outside the measurement window."""

    def __init__(self, device):
        self.device = device
        self.totals = dict.fromkeys(PHASES, 0.0)
        self.microsteps = []

    @contextmanager
    def phase(self, key):
        synchronize(self.device)
        start = clock()
        yield
        synchronize(self.device)
        elapsed = (clock() - start) * 1000
        self.totals[key] += elapsed

    def report(self, steps, world):
        row = [self.totals[k] / steps for k in PHASES]
        row.append(float(np.mean(self.microsteps)))
        rows = np.array(gather_rows(row, self.device, world))
        per_rank = rows[:, -1].tolist()
        return dict(phase_ms=dict(zip(PHASES, rows[:, :-1].mean(axis=0).tolist())),
                    rank_microstep_ms=per_rank, rank_spread_pct=spread_pct(per_rank))


def timed_allreduce(profile, bucket):
    """Time synchronization during profiling."""
    with profile.phase("ddp_sync_ms"):
        values = bucket.buffer()
        values.div_(dist.get_world_size())
        dist.all_reduce(values)
    future = torch.futures.Future()
    future.set_result(values)
    return future


def wrap(model, device):
    return DistributedDataParallel(model, device_ids=None if device.type == "cpu" else [device.index],
                                   broadcast_buffers=False)


def train(args, device, rank, world, backend, sampler=None):
    torch.manual_seed(args.seed)
    config = settings()
    data = TokenPack(args.dataset_dir) if args.dataset_dir else load_fixture(args.data)
    model = build_model(config)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != PARAMETERS:
        raise RuntimeError("Unexpected model configuration")
    model = model.to(device)
    wrapped = wrap(model, device) if world > 1 else model
    layout = model.layout
    diffusion = make_diffusion(layout.group_size)
    criterion = MaskedCrossEntropy(layout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.1, betas=(0.9, 0.95))
    ema = PowerFunctionEMA(model=model, enabled=True, stds=[0.05, 0.10])
    ema.register(model)
    initial_head = model.lm_head.weight.detach().clone()
    resident = [training_batch(data, layout, (i * world + rank) * args.micro_groups,
                               args.micro_groups, args.seed, device) for i in range(args.resident_batches)]
    first = resident[0] if resident else training_batch(data, layout, rank * args.micro_groups,
                                                       args.micro_groups, args.seed, device)
    batch_sizes = measure_batch(first, world, args.accum, args.micro_groups)
    del first
    global_samples = batch_sizes["global_samples_per_update"]
    print(json.dumps(dict(stage="device", rank=rank, world_size=world, device=str(device),
                          hardware=device_name(device), backend=backend, torch=str(torch.__version__),
                          parameters=parameters, model_settings=config, **batch_sizes)), flush=True)

    def get_batch(index, phase):
        first_draw = (index * world + rank) * args.micro_groups
        with phase("data_fetch_ms"):
            if resident:
                batch = reindex(resident[index % len(resident)], first_draw, layout.group_size)
            else:
                batch = training_batch(data, layout, first_draw, args.micro_groups, args.seed, torch.device("cpu"))
        with phase("h2d_ms"):
            return move_batch(batch, device)

    def update(step, profile=None):
        phase = profile.phase if profile else nullcontext
        optimizer.zero_grad(set_to_none=True)
        lr = 2e-4 * min(step / args.warmup, 1.) if args.warmup else 2e-4
        for group in optimizer.param_groups:
            group["lr"] = lr
        total_loss = torch.zeros((), device=device)
        for micro in range(args.accum):
            batch = get_batch((step - 1) * args.accum + micro, phase)
            measure_batch(batch, world, args.accum, args.micro_groups)
            sync = wrapped.no_sync() if world > 1 and micro + 1 < args.accum else nullcontext()
            with sync:
                with phase("noise_prep_ms"):
                    inputs, context = prepare_step(batch, diffusion, args.seed)
                with phase("fwd_bwd_ms"):
                    loss = prepared_loss(wrapped, inputs, context, criterion, device, args.precision)
                    (loss / args.accum).backward()
            total_loss += loss.detach() / args.accum
        with phase("clip_opt_ms"):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            valid_ranks = (torch.isfinite(norm) & (norm > 0)).int()
            if world > 1:
                dist.all_reduce(valid_ranks)
            if valid_ranks.item() != world:
                raise FloatingPointError("Invalid gradient norm on at least one rank")
            optimizer.step()
        with phase("ema_ms"):
            ema.update(current_num_samples=step * global_samples, batch_size=global_samples)
        if world > 1:
            dist.all_reduce(total_loss)
        return total_loss, norm, lr

    # Defer reporting until timing ends.
    durations, records = [], []
    for step in range(1, args.steps + 1):
        if step == args.timing_warmup + 1:
            reset_peak_memory_stats(device)
            fence(device)
            start = previous = clock()
        loss, norm, lr = update(step)
        synchronize(device)
        if step > args.timing_warmup:
            now = clock()
            durations.append(now - previous)
            previous = now
        if rank == 0:
            records.append(dict(stage="train", step=step, loss=loss.item() / world,
                                grad_norm=norm.item(), lr=lr, global_samples=global_samples, **batch_sizes))
    elapsed = previous - start
    peaks = memory_stats(device)
    rows = np.asarray(gather_rows([elapsed, *durations], device, world))
    timing = timing_summary(rows[:, 1:].max(axis=0).tolist(), global_samples, world,
                            config, window_seconds=float(rows[:, 0].max()))
    memory = gather_rows([v if v is not None else -1 for v in peaks.values()], device, world)
    for key, value in zip(peaks, np.max(memory, axis=0).tolist()):
        peaks[key] = value if value >= 0 else None
    for entry in records:
        print(json.dumps(entry, allow_nan=False), flush=True)

    head = model.lm_head.weight.detach()
    delta = (head - initial_head).abs().max().item()
    if not np.isfinite(delta) or delta <= 0:
        raise RuntimeError("Missing or nonfinite optimizer update")
    if world > 1:
        reference = head.clone()
        dist.broadcast(reference, src=0)
        different = (head != reference).any().long()
        dist.all_reduce(different)
        if different.item():
            raise RuntimeError("Inconsistent weights across ranks")

    holdout = {}
    if args.eval_holdout:
        holdout = evaluate_holdout(model, data, diffusion, criterion, device, args.precision,
                                   rank, world, args.holdout_max_groups)
    if rank == 0:
        val = None
        if not args.skip_validation:
            model.eval()
            with torch.no_grad():
                validation = batch_for_draw(data, layout, 0, args.seed + 1, device, validation=True)
                val = forward_loss(model, validation, diffusion, criterion, args.seed + 1, device, args.precision).item()
            model.train()
        result = dict(step=args.steps, data_sha256=file_sha256(data.manifest_path if args.dataset_dir else args.data),
                      model_settings=config, world_size=world, device=str(device), precision=args.precision,
                      training_seed=args.seed, accumulation=args.accum, warmup_steps=args.warmup,
                      parameters=parameters, **batch_sizes, grad_norm=norm.item(),
                      head_update_max=delta, validation_loss=val)
        if not args.skip_checkpoint:
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            shadow = {**state, **{k: v.detach().cpu() for k, v in ema.shadow_params[0].items()}}
            with atomic_output(args.output) as stream:
                torch.save({**result, "model": state, "ema": shadow}, stream)
            print(json.dumps(dict(stage="checkpoint", **result, output=str(args.output))), flush=True)
            del state, shadow
    fence(device)

    diagnostics = dict(phase_ms=None, rank_microstep_ms=None, rank_spread_pct=None)
    if args.phase_profile_steps:
        profile = Profile(device)
        if world > 1:
            # Register the hook only on the profiling run.
            del wrapped
            wrapped = wrap(model, device)
            wrapped.register_comm_hook(profile, timed_allreduce)
        for extra in range(1, args.phase_profile_steps + 1):
            step = args.steps + extra
            update(step, profile)
            # Exclude gradient exchange from this timing.
            optimizer.zero_grad(set_to_none=True)
            batch = get_batch((step - 1) * args.accum, nullcontext)
            inputs, context = prepare_step(batch, diffusion, args.seed)
            fence(device)
            begin = clock()
            with wrapped.no_sync() if world > 1 else nullcontext():
                (prepared_loss(wrapped, inputs, context, criterion, device, args.precision) / args.accum).backward()
            synchronize(device)
            profile.microsteps.append((clock() - begin) * 1000)
        profile.totals["fwd_bwd_ms"] -= profile.totals["ddp_sync_ms"]
        diagnostics = profile.report(args.phase_profile_steps, world)
    if rank == 0:
        summary = dict(stage="training_summary", **result, **timing, **peaks, **diagnostics, **holdout,
                       loss=records[-1]["loss"], backend=backend, resident_batches=len(resident),
                       timing_warmup=args.timing_warmup, phase_profile_steps=args.phase_profile_steps,
                       telemetry=sampler.samples if sampler else None)
        if args.summary_json:
            write_json(args.summary_json, summary)
        print(json.dumps(summary, allow_nan=False), flush=True)
        return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_args(parser)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data", type=Path, default=Path("data/fixture.npz"))
    data.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/checkpoint.pt"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--micro-groups", type=int, choices=SUPPORTED_MICRO_GROUPS, default=DEFAULT_MICRO_GROUPS)
    parser.add_argument("--accum", type=int, help="Microbatches per rank per update")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--timing-warmup", type=int, default=0)
    parser.add_argument("--resident-batches", type=int, nargs="?", const=1, default=0)
    parser.add_argument("--phase-profile-steps", type=int, default=0)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--eval-holdout", action="store_true")
    parser.add_argument("--holdout-max-groups", type=int)
    args = parser.parse_args(argv)
    if args.accum is None:
        args.accum = default_accumulation(args.micro_groups)
    if (min(args.steps, args.accum) < 1 or args.timing_warmup >= args.steps
            or min(args.warmup, args.seed, args.timing_warmup, args.phase_profile_steps, args.resident_batches) < 0):
        parser.error("Invalid batch, step, seed or warmup settings")
    if args.eval_holdout and not args.dataset_dir:
        parser.error("--eval-holdout requires --dataset-dir")
    if args.holdout_max_groups is not None and (not args.eval_holdout or args.holdout_max_groups < 1):
        parser.error("--holdout-max-groups requires a positive limit and --eval-holdout")
    paths = [p.resolve() for p in (args.output, args.summary_json, args.data) if p]
    if len(paths) != len(set(paths)) or (args.dataset_dir and any(
            p.is_relative_to(args.dataset_dir.resolve()) for p in paths[:-1])):
        parser.error("Use separate input and output paths")
    return args


def main():
    args = parse_args()
    with distributed(args) as (device, rank, world, backend):
        torch.use_deterministic_algorithms(True)
        with Sampler(args.smi_cmd if rank == 0 else None) as sampler:
            train(args, device, rank, world, backend, sampler)


if __name__ == "__main__":
    main()
