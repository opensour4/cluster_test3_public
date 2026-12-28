"""Device and runtime helpers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import threading
import time

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from runtime import add_device_args, resolve_device, write_json

clock = time.perf_counter
IS_MACOS = bool(platform.mac_ver()[0])
GIB = 1 << 30
MIB = 1 << 20


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    add_device_args(parser)
    parser.add_argument("--output", "--summary-json", type=Path)
    parser.add_argument("--smoke", action="store_true")
    return parser


def add_launch_args(parser):
    parser.add_argument("--nproc-per-node", "--cards", type=int)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29500)


def device_flags(args):
    flags = ["--device", args.device, "--precision", args.precision]
    for name in ("plugin", "backend", "smi_cmd"):
        value = getattr(args, name)
        if value:
            flags.extend(["--" + name.replace("_", "-"), value])
    return flags


def launcher(args, local, *, nodes=None, offset=0):
    nodes = args.nnodes if nodes is None else nodes
    if local < 1 or not 0 <= args.node_rank < nodes or not 0 < args.master_port + offset < 65536:
        raise ValueError("Invalid launch settings or port")
    if local * nodes == 1:
        return [sys.executable]
    flags = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={local}"]
    if nodes == 1:
        return flags + ["--standalone"]
    return flags + [f"--nnodes={nodes}", f"--node-rank={args.node_rank}",
                    f"--master-addr={args.master_addr}", f"--master-port={args.master_port + offset}"]


def emit(args, **result):
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def module(device):
    return getattr(torch, device.type, None)


def device_call(device, key, default=None):
    fn = getattr(module(device), key, None)
    if not callable(fn):
        return default
    try:
        return fn(device)
    except TypeError:
        return fn()


def device_name(device):
    return str(device_call(device, "get_device_name", device.type))


def visible_devices(device):
    if device.type == "cpu":
        return 1
    fn = getattr(module(device), "device_count", None)
    return int(fn()) if callable(fn) else 1


def local_size(args, device):
    total = args.nproc_per_node
    if total is None:
        total = 1 if ":" in args.device else visible_devices(device)
    if total < 1 or (device.type != "cpu" and total > visible_devices(device)):
        raise ValueError("Invalid number of local devices")
    if ":" in args.device and total > 1:
        raise ValueError("Pass an unindexed device type for multiple ranks")
    return total


def synchronize(device):
    if device.type != "cpu":
        if hasattr(module(device), "synchronize"):
            device_call(device, "synchronize")
        else:
            torch.ones((), device=device).item()


def reset_peak_memory_stats(device):
    if device.type != "cpu":
        device_call(device, "reset_peak_memory_stats")


def empty_cache(device):
    fn = getattr(module(device), "empty_cache", None)
    if callable(fn):
        fn()


def memory_stats(device):
    stats = {}
    for field, method in (("allocated", "max_memory_allocated"), ("reserved", "max_memory_reserved")):
        value = device_call(device, method) if device.type != "cpu" else None
        stats[f"peak_{field}_gib"] = None if value is None else value / GIB
    if device.type == "cpu":
        import resource
        scale = 1 if IS_MACOS else 1024
        stats["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / GIB
    return stats


def timed_ms(device, fn, repeats=1):
    """Return synchronized milliseconds per call."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    synchronize(device)
    event = getattr(module(device), "Event", None) if device.type != "cpu" else None
    start = end = None
    if event is not None:
        try:
            start, end = event(enable_timing=True), event(enable_timing=True)
            start.record()
        except (TypeError, AttributeError, RuntimeError, NotImplementedError):
            start = None
    begin = clock()
    for _ in range(repeats):
        fn()
    if start is not None:
        try:
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
            if ms > 0:
                return ms / repeats
        except (TypeError, AttributeError, RuntimeError, NotImplementedError):
            pass
    synchronize(device)
    return (clock() - begin) * 1000 / repeats


def capture(command, timeout=5):
    if not command or not command.strip():
        return None
    try:
        result = subprocess.run(shlex.split(command), capture_output=True, text=True,
                                errors="replace", timeout=timeout, check=False)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return {"exit_code": result.returncode, "stdout": result.stdout[:65536], "stderr": result.stderr[:4096]}


class Sampler:
    def __init__(self, command, interval=1.0):
        self.command = command
        self.interval = interval
        self.samples = [] if command else None
        self.stop = threading.Event()

    def _poll(self):
        while True:
            record = capture(self.command)
            if record is not None:
                self.samples.append(dict(time=time.time(), **record))
            if self.stop.wait(self.interval):
                return

    def __enter__(self):
        if self.command:
            self.worker = threading.Thread(target=self._poll, daemon=True)
            self.worker.start()
        return self

    def __exit__(self, *_):
        if self.command:
            self.stop.set()
            self.worker.join()


@contextmanager
def distributed(args):
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.environ["LOCAL_RANK"]) if world > 1 else None
    device = resolve_device(args.device, args.plugin, local)
    backend = args.backend
    if world > 1:
        if not backend:
            backend = dist.Backend.default_device_backend_map.get(device.type)
        if not backend:
            raise ValueError("Specify --backend for this device")
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    try:
        yield device, rank, world, backend
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def fence(device):
    synchronize(device)
    if dist.is_initialized():
        dist.barrier()
        synchronize(device)


def gather_rows(values, device, world):
    row = torch.tensor(values, dtype=torch.float64, device=device)
    if world == 1:
        return [row.tolist()]
    rows = [torch.empty_like(row) for _ in range(world)]
    dist.all_gather(rows, row)
    return [r.tolist() for r in rows]


def spread_pct(values):
    return 100 * (max(values) / min(values) - 1) if values and min(values) > 0 else None
