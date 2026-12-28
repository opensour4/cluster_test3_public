"""Run benchmarks and bundle results."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from benchmarks._device import ROOT, add_launch_args, clock, device_flags, launcher, local_size
from runtime import add_device_args, device_spec, file_sha256, write_json

STAGES = ("env", "roofline", "comm", "verify", "train", "layers")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_args(parser)
    add_launch_args(parser)
    parser.add_argument("--mode", choices=("quick", "standard", "full"), default="quick")
    parser.add_argument("--stages", nargs="+", help="Comma or space separated stages")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", "--out-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--run-id")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--health-cmd")
    parser.add_argument("--storage-dir", type=Path)
    parser.add_argument("--burnin-seconds", type=float)
    parser.add_argument("--sizes", nargs="+")
    parser.add_argument("--phase-profile-steps", type=int)
    parser.add_argument("--holdout-max-groups", type=int)
    parser.add_argument("--timing-warmup", type=int)
    parser.add_argument("--resident-batches", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--dataset-steps", type=int)
    parser.add_argument("--accum", type=int)
    parser.add_argument("--micro-groups", choices=(1, 2), type=int)
    parser.add_argument("--scaling", choices=("strong", "weak", "both"))
    args = parser.parse_args(argv)
    if args.stages:
        args.stages = [part for s in args.stages for part in s.split(",")]
    else:
        args.stages = list(STAGES[:3] if args.mode == "quick" else STAGES)
        if args.dataset_dir and "train" not in args.stages:
            args.stages.append("train")
    if set(args.stages) - set(STAGES) or len(set(args.stages)) != len(args.stages):
        parser.error("Select each stage at most once from " + ", ".join(STAGES))
    if not 0 <= args.node_rank < args.nnodes:
        parser.error("Invalid node rank")
    if args.run_id is None:
        args.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id):
        parser.error("Invalid run ID")
    if args.nnodes > 1:
        args.run_id += f"_node{args.node_rank}"
    if args.dataset_dir:
        args.dataset_dir = args.dataset_dir.resolve()
    if args.storage_dir:
        args.storage_dir = args.storage_dir.resolve()
    return args


def options(args, *names):
    flags = []
    for name in names:
        value = getattr(args, name)
        if value is not None:
            flags.extend(["--" + name.replace("_", "-"), str(value)])
    return flags


def command(args, stage, local, receipt):
    common = device_flags(args)
    if stage == "verify":
        return [sys.executable, str(ROOT / "verify.py"), *common]
    program = launcher(args, local) if stage == "comm" else [sys.executable]
    cmd = program + [str(ROOT / "benchmarks" / f"bench_{stage}.py"), *common,
                     "--output", str(receipt)]
    if args.smoke or args.mode == "quick":
        cmd.append("--smoke")
    if stage == "env":
        cmd.extend(options(args, "health_cmd", "storage_dir"))
    elif stage == "roofline":
        cmd.extend(["--cards", str(1 if args.device.split(":")[0] == "cpu" else local)])
        cmd.extend(options(args, "burnin_seconds"))
    elif stage == "comm":
        if args.sizes:
            cmd.extend(["--sizes", *args.sizes])
        if args.mode == "full" and not args.smoke:
            cmd.extend(["--repeats", "50"])
    elif stage == "train":
        cmd.extend(["--nproc-per-node", str(local)])
        cmd.extend(options(args, "nnodes", "node_rank", "master_addr", "master_port", "dataset_dir",
                           "phase_profile_steps", "holdout_max_groups", "timing_warmup",
                           "resident_batches", "accum", "micro_groups", "steps", "dataset_steps", "scaling"))
        if args.mode != "quick" and not args.smoke and args.phase_profile_steps is None:
            cmd.extend(["--phase-profile-steps", "3" if args.mode == "full" else "1"])
        if args.mode == "full" and args.scaling is None:
            cmd.extend(["--scaling", "both"])
    elif stage == "layers" and args.mode == "full" and not args.smoke:
        cmd.extend(["--steps", "10"])
    return cmd


def seal(directory):
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    sums = directory / "SHA256SUMS.txt"
    sums.write_text("".join(f"{file_sha256(p)}  {p.relative_to(directory).as_posix()}\n" for p in files))
    bundle = directory.parent / f"bundle_{directory.name}.tar.gz"
    with tarfile.open(bundle, "x:gz") as archive:
        for path in [*files, sums]:
            archive.add(path, arcname=str(path.relative_to(directory.parent)), recursive=False)
    return bundle


def execute(args):
    device = device_spec(args.device, args.plugin)
    local = local_size(args, device)
    directory = args.output_dir.resolve() / args.run_id
    directory.mkdir(parents=True, exist_ok=False)
    summary = dict(run_id=args.run_id, mode=args.mode, device=args.device, precision=args.precision,
                   nnodes=args.nnodes, node_rank=args.node_rank, local_size=local, stages={})
    ok = True
    for stage in args.stages:
        receipt, log = directory / f"{stage}.json", directory / f"{stage}.log"
        cmd = command(args, stage, local, receipt)
        print(f"Running {stage} in {directory}", flush=True)
        start = clock()
        error = None
        try:
            with log.open("w") as stream:
                result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            if stage == "verify":
                lines = log.read_text().splitlines()
                value = next(json.loads(line) for line in reversed(lines) if line.startswith("{"))
                write_json(receipt, value)
            if stage == "comm" and args.node_rank != 0 and result.returncode == 0:
                write_json(receipt, dict(stage=stage, metrics_on_node=0, node_rank=args.node_rank))
            if result.returncode:
                raise RuntimeError(f"Stage exited with code {result.returncode}")
            record = json.loads(receipt.read_text())
            if not record.get("pass", True) or record.get("stage") not in (stage, "numeric_verification"):
                raise ValueError("Stage receipt failed validation")
        except (OSError, ValueError, RuntimeError, StopIteration) as exc:
            error = str(exc) or "Missing stage receipt"
            if not receipt.exists():
                write_json(receipt, {"stage": stage, "pass": False, "error": error})
            ok = False
        summary["stages"][stage] = dict(seconds=clock() - start, receipt=receipt.name, log=log.name,
                                        success=error is None, error=error)
        if error:
            print(f"{stage} failed. See {log}", file=sys.stderr)
            break
    summary["success"] = ok
    write_json(directory / "suite_summary.json", summary)
    bundle = seal(directory)
    print(json.dumps(dict(success=ok, directory=str(directory), bundle=str(bundle))))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(execute(parse_args()))
