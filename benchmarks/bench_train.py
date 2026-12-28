"""Benchmark training in separate processes."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._device import (ROOT, add_launch_args, device_flags, emit, launcher,
                                local_size, parser_for)
from model_config import SUPPORTED_MICRO_GROUPS, default_accumulation
from runtime import device_spec


@dataclass(frozen=True)
class Run:
    name: str
    world: int
    accum: int
    loaded: bool = False


def plans(local, nodes, accum, scaling, loaded):
    world = local * nodes
    strong = scaling in ("strong", "both")
    fixed = math.lcm(world, accum) if strong else accum
    runs = [Run("single", 1, fixed)]
    if world > 1:
        if strong:
            runs.append(Run("strong", world, fixed // world))
        if scaling in ("weak", "both"):
            if fixed != accum:
                runs.append(Run("single_weak", 1, accum))
            runs.append(Run("weak", world, accum))
    if loaded:
        runs.append(Run("dataset", world, accum, True))
    return runs


def efficiency(baseline, parallel, world):
    return 100 * parallel / (world * baseline)


def train_command(args, run, local, output, index):
    program = ([sys.executable] if run.world == 1 else launcher(args, local, offset=index))
    steps = args.dataset_steps if run.loaded else args.steps
    cmd = program + [str(ROOT / "train.py"), *device_flags(args), "--skip-validation", "--skip-checkpoint",
                     "--summary-json", str(output), "--steps", str(steps), "--accum", str(run.accum),
                     "--micro-groups", str(args.micro_groups), "--timing-warmup", str(args.timing_warmup),
                     "--phase-profile-steps", str(args.phase_profile_steps)]
    if run.loaded:
        cmd += ["--dataset-dir", str(args.dataset_dir.resolve()), "--eval-holdout"]
        if args.holdout_max_groups:
            cmd += ["--holdout-max-groups", str(args.holdout_max_groups)]
    else:
        cmd += ["--resident-batches", str(args.resident_batches)]
    return cmd


def execute(args, local, directory):
    runs = plans(local, args.nnodes, args.accum, args.scaling, bool(args.dataset_dir))
    rows = []
    baseline = {}
    env = os.environ.copy()
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                "MASTER_ADDR", "MASTER_PORT", "ROLE_RANK", "ROLE_WORLD_SIZE"):
        env.pop(key, None)
    for index, run in enumerate(runs):
        output = directory / (run.name + ".json")
        log = directory / (run.name + ".log")
        cmd = train_command(args, run, local, output, index)
        with log.open("w") as stream:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Worker failed, see {log}\n{log.read_text(errors='replace')[-2000:]}")
        if run.world > 1 and args.node_rank != 0:
            rows.append(dict(case=run.name, world_size=run.world, metrics_on_node=0))
            continue
        row = json.loads(output.read_text())
        if row["world_size"] != run.world or row["accumulation"] != run.accum:
            raise ValueError("Worker rank or accumulation settings differ")
        rate = row["samples_per_sec"]
        if run.world == 1 and not run.loaded:
            baseline[run.name] = rate
        ref = baseline.get("single_weak", baseline["single"]) if run.name == "weak" else baseline["single"]
        pct = None if run.loaded else (100.0 if run.world == 1 else efficiency(ref, rate, run.world))
        rows.append(dict(case=run.name, scaling_efficiency_pct=pct, **row))
    return rows


def main():
    parser = parser_for(__doc__)
    add_launch_args(parser)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--scaling", choices=("strong", "weak", "both"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--dataset-steps", type=int)
    parser.add_argument("--holdout-max-groups", type=int)
    parser.add_argument("--timing-warmup", type=int)
    parser.add_argument("--phase-profile-steps", type=int, default=0)
    parser.add_argument("--micro-groups", type=int, choices=SUPPORTED_MICRO_GROUPS, default=1)
    parser.add_argument("--accum", type=int)
    parser.add_argument("--resident-batches", type=int, default=1)
    args = parser.parse_args()
    if args.scaling is None:
        args.scaling = "both" if args.nnodes > 1 else "weak"
    if args.steps is None:
        args.steps = 1 if args.smoke else 30
    if args.dataset_steps is None:
        args.dataset_steps = 1 if args.smoke else 60
    if args.smoke and args.holdout_max_groups is None:
        args.holdout_max_groups = 1
    if args.accum is None:
        args.accum = 1 if args.smoke else default_accumulation(args.micro_groups)
    shortest = min(args.steps, args.dataset_steps) if args.dataset_dir else args.steps
    if args.timing_warmup is None:
        args.timing_warmup = 0 if args.smoke else min(5, shortest - 1)
    if (min(args.steps, args.dataset_steps, args.accum, args.resident_batches) < 1
            or not 0 <= args.timing_warmup < shortest or args.phase_profile_steps < 0
            or not 0 <= args.node_rank < args.nnodes
            or (args.holdout_max_groups is not None and args.holdout_max_groups < 1)):
        parser.error("Invalid steps, warmup, rank or batch size")
    device = device_spec(args.device, args.plugin)
    local = local_size(args, device)
    if args.output:
        directory = args.output.resolve().with_suffix(".workers")
        directory.mkdir(parents=True, exist_ok=True)
    else:
        Path("runs").mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(dir="runs", prefix="train-")).resolve()
    rows = execute(args, local, directory)
    emit(args, stage="train", nnodes=args.nnodes, node_rank=args.node_rank,
         local_size=local, results=rows)


if __name__ == "__main__":
    main()
