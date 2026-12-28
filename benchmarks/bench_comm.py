"""Measure collective latency and bandwidth."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._device import (GIB, MIB, Sampler, add_launch_args, distributed, emit, empty_cache,
                                fence, gather_rows, launcher, memory_stats, parser_for,
                                reset_peak_memory_stats, timed_ms)
from model_config import PARAMETERS

OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "broadcast")
SIZES = (4096, MIB, 16 * MIB, 64 * MIB, 256 * MIB, 2 * PARAMETERS, 4 * PARAMETERS, GIB, 4 * GIB)
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def parse_bytes(value):
    token = value.strip().lower()
    for unit, scale in (("kib", 1024), ("mib", MIB), ("gib", GIB), ("b", 1)):
        if token.endswith(unit):
            size = int(float(token[:-len(unit)]) * scale)
            break
    else:
        size = int(token)
    if size < 1:
        raise ValueError("Message sizes must be positive")
    return size


def bandwidth(op, size, ms, world):
    if op not in OPS or min(size, ms, world) <= 0:
        raise ValueError("Invalid collective, size, time or world size")
    alg = size / (ms * 1e6)
    factor = (world - 1) / world
    if op == "all_reduce":
        factor *= 2
    if op == "broadcast":
        factor = 1.0
    return dict(algbw_gb_s=alg, busbw_gb_s=alg * factor)


def statistics(op, size, times, world):
    median = float(np.median(times))
    return dict(p50_ms=median, p95_ms=float(np.percentile(times, 95)), min_ms=min(times),
                max_ms=max(times), **bandwidth(op, size, median, world))


class Payload:
    """Message size includes all partitions."""

    def __init__(self, op, size, dtype, device, rank, world):
        self.op, self.rank, self.world = op, rank, world
        parts = world if op in ("all_gather", "reduce_scatter", "all_to_all") else 1
        alignment = dtype.itemsize * parts
        chunk = (size + alignment - 1) // alignment
        self.nbytes = chunk * alignment
        self.src = torch.empty(chunk if op == "all_gather" else chunk * parts, device=device, dtype=dtype)
        if op in ("broadcast", "all_reduce"):
            self.dest = self.src
        else:
            self.dest = torch.empty(chunk if op == "reduce_scatter" else chunk * parts,
                                    device=device, dtype=dtype)
        self.reset()

    def reset(self):
        if self.op == "reduce_scatter":
            for i, block in enumerate(self.src.chunk(self.world)):
                block.fill_((self.rank + i) % 3 == 0)
        elif self.op == "all_to_all":
            for i, block in enumerate(self.src.chunk(self.world)):
                block.fill_((self.rank * 17 + i) % 127)
        elif self.op == "all_reduce":
            self.src.fill_(self.rank % 2 + 1)
        else:
            self.src.fill_(self.rank % 127 + 1)

    def run(self):
        if self.world == 1:
            self.dest.copy_(self.src)
        elif self.op == "all_reduce":
            dist.all_reduce(self.src)
        elif self.op == "broadcast":
            dist.broadcast(self.src, src=0)
        elif self.op == "all_gather":
            dist.all_gather_into_tensor(self.dest, self.src)
        elif self.op == "reduce_scatter":
            dist.reduce_scatter_tensor(self.dest, self.src)
        elif self.op == "all_to_all":
            dist.all_to_all_single(self.dest, self.src)
        else:
            raise ValueError(self.op)

    def check(self):
        ranks = range(self.world)
        if self.op == "all_reduce":
            expected = [sum(i % 2 + 1 for i in ranks)]
        elif self.op == "reduce_scatter":
            expected = [sum((i + self.rank) % 3 == 0 for i in ranks)]
        elif self.op == "all_to_all":
            expected = [(i * 17 + self.rank) % 127 for i in ranks]
        elif self.op == "all_gather":
            expected = [i % 127 + 1 for i in ranks]
        else:
            expected = [1]
        for block, value in zip(self.dest.chunk(len(expected)), expected):
            for part in block.split(16 * MIB):
                if not torch.all(part == value):
                    raise ArithmeticError(f"{self.op} mismatch on rank {self.rank}")


def measure(op, size, precision, device, rank, world, warmup, repeats):
    payload = Payload(op, size, DTYPES[precision], device, rank, world)
    times = []
    for iteration in range(warmup + repeats):
        if op in ("all_reduce", "broadcast"):
            payload.reset()
        fence(device)
        elapsed = timed_ms(device, payload.run)
        if iteration >= warmup:
            times.append(elapsed)
    payload.check()
    # Use the slowest rank for each iteration.
    latencies = np.max(gather_rows(times, device, world), axis=0).tolist()
    metrics = statistics(op, payload.nbytes, latencies, world)
    if world == 1:
        metrics.update(algbw_gb_s=None, busbw_gb_s=None)
    return dict(op=op, requested_bytes=size, message_bytes=payload.nbytes, precision=precision,
                verified=True, **metrics)


def main():
    parser = parser_for(__doc__)
    add_launch_args(parser)
    parser.add_argument("--sizes", "--sizes-bytes", nargs="+")
    parser.add_argument("--ops", nargs="+", default=OPS)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup", type=int)
    args = parser.parse_args()
    local = args.nproc_per_node if args.nproc_per_node is not None else 1
    if "RANK" not in os.environ and local * args.nnodes > 1:
        subprocess.run(launcher(args, local) + [__file__, *sys.argv[1:]], check=True)
        return
    ops = [s for arg in args.ops for s in arg.split(",")]
    sizes = ([parse_bytes(v) for arg in args.sizes for v in arg.split(",")] if args.sizes
             else (4096, MIB) if args.smoke else SIZES)
    warmup = args.warmup if args.warmup is not None else (1 if args.smoke else 5)
    repeats = args.repeats if args.repeats is not None else (3 if args.smoke else 20)
    if set(ops) - set(OPS) or warmup < 0 or repeats < 1 or min(local, args.nnodes) < 1:
        parser.error("Invalid operation, launch settings or repetitions")
    with distributed(args) as (device, rank, world, backend):
        reset_peak_memory_stats(device)
        rows = []
        with Sampler(args.smi_cmd if rank == 0 else None) as sampler:
            for size in sizes:
                precision = {2 * PARAMETERS: "bf16", 4 * PARAMETERS: "fp32"}.get(size, args.precision)
                for op in ops:
                    rows.append(measure(op, size, precision, device, rank, world, warmup, repeats))
                empty_cache(device)
        local_world = int(os.getenv("LOCAL_WORLD_SIZE", local))
        if rank == 0:
            emit(args, stage="comm", world_size=world, nnodes=world // local_world,
                 local_size=local_world, backend=backend, device=str(device), local_only=world == 1,
                 results=rows, telemetry=sampler.samples, **memory_stats(device))


if __name__ == "__main__":
    main()
