"""Inspect the runtime and measure local I/O."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import random
import shutil
import sys
import tempfile

import numpy as np
import scipy
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._device import (IS_MACOS, MIB, Sampler, capture, clock, device_call, device_name, emit,
                                parser_for, resolve_device, visible_devices)


def memory_bytes():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, KeyError):
        if IS_MACOS:
            import ctypes
            total = ctypes.c_uint64()
            size = ctypes.c_size_t(ctypes.sizeof(total))
            if ctypes.CDLL(None).sysctlbyname(b"hw.memsize", ctypes.byref(total),
                                              ctypes.byref(size), None, 0) == 0:
                return total.value
        return None


def cpu_info():
    nodes = sorted(Path("/sys/devices/system/node").glob("node[0-9]*"))
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[-1].strip()
                break
    topology = {node.name: (node / "cpulist").read_text().strip()
                for node in nodes if (node / "cpulist").is_file()}
    return dict(model=cpu, architecture=platform.machine(), logical_cores=os.cpu_count(),
                numa_nodes=len(nodes) or None, numa_cpus=topology, ram_bytes=memory_bytes())


def io_probe(root, mib, operations):
    root = Path(root)
    if not root.is_dir():
        return None
    total, _, free = shutil.disk_usage(root)
    size = min(mib * MIB, (free // 4 // MIB) * MIB)
    result = dict(total_bytes=total, free_bytes=free, test_bytes=size, random_block_bytes=4096)
    if not size:
        return dict(result, error="insufficient space")
    block = os.urandom(MIB)
    rng = random.Random(3407)
    offsets = [rng.randrange(size // 4096) * 4096 for _ in range(operations)]
    try:
        with tempfile.TemporaryFile(dir=root, buffering=0) as stream:
            begin = clock()
            for _ in range(size // MIB):
                if stream.write(block) != MIB:
                    raise OSError("short write")
            os.fsync(stream.fileno())
            result["write_gb_s"] = size / (clock() - begin) / 1e9
            stream.seek(0)
            buffer = bytearray(MIB)
            begin = clock()
            for _ in range(size // MIB):
                if stream.readinto(buffer) != MIB:
                    raise OSError("short read")
            result["read_gb_s"] = size / (clock() - begin) / 1e9
            if buffer != block:
                raise OSError("storage mismatch")
            begin = clock()
            for offset in offsets:
                if len(os.pread(stream.fileno(), 4096, offset)) != 4096:
                    raise OSError("short random read")
            result["random_read_iops"] = operations / (clock() - begin)
            result["buffered"] = True
    except OSError as exc:
        result["error"] = str(exc)
    return result


def inventory(device):
    cards = []
    if device.type != "cpu":
        for i in range(visible_devices(device)):
            other = torch.device(device.type, i)
            properties = device_call(other, "get_device_properties")
            capacity = getattr(properties, "total_memory", None)
            if capacity is None:
                info = device_call(other, "mem_get_info")
                capacity = info[1] if info else None
            cards.append(dict(device=str(other), name=device_name(other), memory_bytes=capacity))
    return dict(os=platform.system(), kernel=platform.release(), python=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
                cpu=cpu_info(), accelerator_total=len(cards), accelerators=cards)


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--health-cmd")
    parser.add_argument("--storage-dir", type=Path, default=Path.cwd())
    parser.add_argument("--io-mib", type=int)
    args = parser.parse_args()
    if args.io_mib is not None and args.io_mib < 1:
        parser.error("--io-mib must be positive")
    device = resolve_device(args.device, args.plugin)
    with Sampler(args.smi_cmd) as sampler:
        result = inventory(device)
        for name, path in (("storage", args.storage_dir), ("shm", Path("/dev/shm"))):
            result[name] = io_probe(path, args.io_mib or (2 if args.smoke else 256), 64 if args.smoke else 8192)
        result["health"] = capture(args.health_cmd, timeout=30)
    emit(args, stage="env", device=str(device), telemetry=sampler.samples, **result)


if __name__ == "__main__":
    main()
