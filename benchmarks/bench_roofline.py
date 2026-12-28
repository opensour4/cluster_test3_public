"""Measure compute and memory throughput."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import threading

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._device import (MIB, Sampler, clock, emit, empty_cache, local_size, memory_stats,
                                parser_for, reset_peak_memory_stats, resolve_device, spread_pct,
                                synchronize, timed_ms)
from model_config import FEATURE_DIM, GROUP_SIZE

ROWS = 2 * GROUP_SIZE * (5 + (FEATURE_DIM + 31) // 32)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


@dataclass(frozen=True)
class Case:
    name: str
    dtype: str
    layout: str
    mnk: tuple = ()
    nbytes: int = 0


def square(size, layout="NT", dtype="bf16"):
    return Case(f"{dtype}_{size}_{layout.lower()}", dtype, layout, (size,) * 3)


def copies(sizes=(512, 1024, 2048)):
    return [Case(f"copy_{mib}mib", "bf16", "copy", nbytes=mib * MIB) for mib in sizes]


def simultaneous_cases(smoke=False):
    if smoke:
        return [square(128), square(128, "NN"), square(128, dtype="fp16"), *copies((1,))]
    cases = [square(n, layout) for n in (4096, 8192, 12288, 16384) for layout in ("NN", "NT")]
    return cases + [
        Case("bf16_16384x8192x8192_nt", "bf16", "NT", (16384, 8192, 8192)),
        square(8192, dtype="fp16"),
        Case("w12.fwd", "bf16", "NT", (ROWS, 5120, 640)),
        Case("w12.dx", "bf16", "NT", (ROWS, 640, 5120)),
        Case("w3.fwd", "bf16", "NN", (ROWS, 640, 2560)),
        Case("w3.dx", "bf16", "NT", (ROWS, 2560, 640)),
        Case("qkv.fwd", "bf16", "NT", (ROWS, 1920, 640)),
        Case("proj.fwd", "bf16", "NT", (ROWS, 640, 640)), *copies()]


def isolated_cases(card, smoke=False):
    cases = simultaneous_cases(smoke)
    if card == 0:
        size = 128 if smoke else 8192
        cases.extend([square(size, "TN"), square(size, "TT"), square(size, dtype="fp32")])
        if not smoke:
            cases.append(square(16384, "TN"))
    return cases


def operation(case, device):
    dtype = DTYPES[case.dtype]
    rng = torch.Generator(device=device).manual_seed(3407)
    options = dict(device=device, dtype=dtype, generator=rng)
    if case.layout == "copy":
        source = torch.randn(case.nbytes // dtype.itemsize, **options)
        dest = torch.empty_like(source)

        def copy_check():
            if not torch.equal(source, dest):
                raise ArithmeticError("Copy mismatch")
            return 0.0

        return lambda: dest.copy_(source), copy_check

    def operand(rows, cols, layout):
        if layout == "T":
            return torch.randn(cols, rows, **options).t()
        return torch.randn(rows, cols, **options)

    m, n, k = case.mnk
    a = operand(m, k, case.layout[0])
    b = operand(k, n, case.layout[1])
    out = torch.empty(m, n, device=device, dtype=dtype)

    def check():
        for block in out.split(2048):
            if not torch.isfinite(block).all():
                raise ArithmeticError(f"Nonfinite output for {case.name}")
        rows = [0, m // 3, m // 2, m - 1]
        cols = [0, n // 3, n // 2, n - 1]
        expected = a[rows].cpu().double() @ b[:, cols].cpu().double()
        actual = out[rows][:, cols].cpu().double()
        tol = {"bf16": 0.02, "fp16": 0.005, "fp32": 0.0001}[case.dtype]
        if not torch.allclose(actual, expected, rtol=tol, atol=tol * k**0.5):
            raise ArithmeticError(f"Matrix mismatch for {case.name}")
        return (actual - expected).abs().max().item()

    return lambda: torch.mm(a, b, out=out), check


def run_case(case, device, repeats, warmup, barrier=None):
    fn, check = operation(case, device)
    for _ in range(warmup):
        fn()
    synchronize(device)
    if barrier:
        barrier.wait()
    elapsed = timed_ms(device, fn, repeats)
    if barrier:
        barrier.wait()
    error = check()
    result = dict(**asdict(case), ms=elapsed, verified=True, max_abs_error=error)
    if case.nbytes:
        result["gb_s"] = 2 * case.nbytes / (elapsed * 1e6)
    else:
        result["tflops"] = 2 * float(np.prod(case.mnk)) / (elapsed * 1e9)
    return result


def burn_stats(windows):
    rates = [w["tflops"] for w in windows]
    half = max(1, len(rates) // 2)
    return dict(windows=windows, mean_tflops=float(np.mean(rates)),
                cov_pct=float(100 * np.std(rates) / np.mean(rates)),
                throttle_drift_pct=float(100 * (np.mean(rates[-half:]) / np.mean(rates[:half]) - 1)))


def burn_in(device, duration, window, smoke, barrier):
    if duration == 0:
        return None
    case = square(256 if smoke else 8192)
    fn, check = operation(case, device)
    fn()
    synchronize(device)
    barrier.wait()
    begin = start = clock()
    batch, iterations = 1, 0
    windows = []
    while True:
        loop = clock()
        for _ in range(batch):
            fn()
        synchronize(device)
        now = clock()
        iterations += batch
        batch = max(1, min(1000, int(batch * min(window / 8, 0.05) / max(now - loop, 1e-9))))
        if now - start >= window or now - begin >= duration:
            rate = 2 * float(np.prod(case.mnk)) * iterations / (now - start) / 1e12
            windows.append(dict(end_s=now - begin, duration_s=now - start, iterations=iterations, tflops=rate))
            start, iterations = now, 0
        if now - begin >= duration:
            break
    barrier.wait()
    return dict(case=asdict(case), verified=True, max_abs_error=check(), **burn_stats(windows))


def benchmark(args, devices):
    def one(card, barrier=None):
        try:
            device = resolve_device(devices[card])
            reset_peak_memory_stats(device)
            cases = simultaneous_cases(args.smoke) if barrier else isolated_cases(card, args.smoke)
            rows = [run_case(case, device, args.repeats, args.warmup, barrier) for case in cases]
            burn = (burn_in(device, args.burnin_seconds, args.window_seconds, args.smoke, barrier)
                    if barrier else None)
            stats = memory_stats(device)
            empty_cache(device)
            return dict(device=str(device), cases=rows, burnin=burn, **stats)
        except BaseException:
            if barrier:
                barrier.abort()
            raise

    isolated = [one(i) for i in range(len(devices))]
    barrier = threading.Barrier(len(devices), timeout=600)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        concurrent = list(pool.map(lambda i: one(i, barrier), range(len(devices))))
    rates = [r["burnin"]["mean_tflops"] for r in concurrent if r["burnin"]]
    return dict(isolated=isolated, simultaneous=concurrent, burnin_seconds=args.burnin_seconds,
                card_spread_pct=spread_pct(rates))


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--cards", "--nproc-per-node", dest="nproc_per_node", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--burnin-seconds", type=float)
    parser.add_argument("--window-seconds", type=float)
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 2 if args.smoke else 10
    if args.burnin_seconds is None:
        args.burnin_seconds = 3 if args.smoke else 60
    if args.window_seconds is None:
        args.window_seconds = 0.5 if args.smoke else 5
    if (args.warmup < 0 or args.repeats < 1 or args.burnin_seconds < 0 or args.window_seconds <= 0
            or not np.isfinite([args.burnin_seconds, args.window_seconds]).all()):
        parser.error("Invalid repetitions or burn-in duration")
    device = resolve_device(args.device, args.plugin)
    total = local_size(args, device)
    if total > 1 and device.type == "cpu":
        parser.error("Use a single CPU for local matrix probes")
    devices = [str(device)] if total == 1 else [f"{device.type}:{i}" for i in range(total)]
    with Sampler(args.smi_cmd) as sampler:
        results = benchmark(args, devices)
    emit(args, stage="roofline", telemetry=sampler.samples, **results)


if __name__ == "__main__":
    main()
