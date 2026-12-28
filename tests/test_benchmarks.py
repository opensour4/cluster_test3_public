from argparse import Namespace
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from benchmarks import _device as hw
from benchmarks import bench_comm as comm
from benchmarks import bench_env as env
from benchmarks import bench_roofline as roof
from benchmarks import bench_train as training
from model_config import FEATURE_DIM, PARAMETERS, dense_model_flops_per_update
from runtime import resolve_device, timing_summary

CPU = torch.device("cpu")


class DeviceTests(unittest.TestCase):
    def test_device_args_and_plugin(self):
        with patch.dict(os.environ, BENCH_SMI_CMD="echo sample"):
            args = hw.parser_for("").parse_args(["--device", "cpu", "--plugin", "math", "--backend", "gloo"])
        self.assertEqual(args.smi_cmd, "echo sample")
        self.assertEqual(resolve_device(args.device, args.plugin, 3), CPU)
        with self.assertRaises(ModuleNotFoundError):
            resolve_device("invalid", "no_such_device_plugin")
        with self.assertRaises(ValueError):
            resolve_device("meta")
        self.assertEqual(hw.visible_devices(CPU), 1)
        self.assertIsNone(hw.memory_stats(CPU)["peak_reserved_gib"])

    def test_device_events_and_fallback(self):
        backend = Mock()
        backend.Event.return_value.elapsed_time.return_value = 4.0
        backend.max_memory_allocated.return_value = hw.GIB
        backend.max_memory_reserved.return_value = hw.GIB * 2
        device = Namespace(type="test", index=2)
        with patch.object(hw, "module", return_value=backend):
            op = Mock()
            self.assertEqual(hw.timed_ms(device, op, 2), 2.0)
            self.assertEqual(len(op.call_args_list), 2)
            self.assertEqual(hw.memory_stats(device), {"peak_allocated_gib": 1, "peak_reserved_gib": 2})
            hw.empty_cache(device)
            hw.reset_peak_memory_stats(device)
            backend.empty_cache.assert_called_once_with()
            backend.reset_peak_memory_stats.assert_called_once_with(device)
            backend.Event.side_effect = TypeError
            self.assertGreater(hw.timed_ms(device, op), 0)
            self.assertEqual(len(op.call_args_list), 3)
            backend.synchronize.assert_called_with(device)

    def test_sampler_io_inventory(self):
        with hw.Sampler(None) as sampler:
            self.assertIsNone(sampler.samples)
        with hw.Sampler("echo healthy") as sampler:
            pass
        self.assertEqual(sampler.samples[0]["stdout"].strip(), "healthy")
        self.assertIsNone(hw.capture("no-such-monitor-tool"))
        with TemporaryDirectory() as name:
            result = env.io_probe(name, 1, 8)
            self.assertFalse(list(Path(name).iterdir()))
            for key in ("read_gb_s", "write_gb_s", "random_read_iops"):
                self.assertGreater(result[key], 0)
            self.assertIsNone(env.io_probe(Path(name) / "missing", 1, 8))
        self.assertEqual(env.inventory(CPU)["accelerator_total"], 0)

    def test_timing_uses_window(self):
        row = timing_summary([1., 2., 3., 4.], 128, 2, window_seconds=12.)
        self.assertEqual(row["mean_step_s"], 3.)
        self.assertEqual(row["median_step_s"], 2.5)
        self.assertAlmostEqual(row["p90_step_s"], 3.7)
        self.assertAlmostEqual(row["p95_step_s"], 3.85)
        self.assertAlmostEqual(row["samples_per_sec"], 128 / 3)
        self.assertAlmostEqual(row["tokens_per_sec"], 128 * FEATURE_DIM / 3)
        self.assertAlmostEqual(row["whole_system_tflops"], dense_model_flops_per_update(128) / 3e12)
        self.assertAlmostEqual(row["effective_tflops_per_card"], row["whole_system_tflops"] / 2)
        self.assertAlmostEqual(row["half_drift_pct"], (3.5 / 1.5 - 1) * 100)
        self.assertAlmostEqual(row["step_cov_pct"], 100 * np.std([1, 2, 3, 4]) / 2.5)
        self.assertAlmostEqual(hw.spread_pct([1, 1.2]), 20)
        with self.assertRaises(ValueError):
            timing_summary([1.], 128, 2, window_seconds=0)


class RooflineTests(unittest.TestCase):
    def test_all_cases(self):
        rows = roof.simultaneous_cases()
        self.assertEqual({r.nbytes // hw.MIB for r in rows if r.nbytes}, {512, 1024, 2048})
        self.assertTrue(all(roof.square(s, layout) in rows for s in (4096, 8192, 12288, 16384)
                            for layout in ("NN", "NT")))
        self.assertIn(roof.square(8192, dtype="fp16"), rows)
        self.assertIn((16384, 8192, 8192), [r.mnk for r in rows])
        self.assertEqual({r.name: r.mnk for r in rows if "." in r.name}, {
            "w12.fwd": (149760, 5120, 640), "w12.dx": (149760, 640, 5120),
            "w3.fwd": (149760, 640, 2560), "w3.dx": (149760, 2560, 640),
            "qkv.fwd": (149760, 1920, 640), "proj.fwd": (149760, 640, 640)})
        for extra in (roof.square(8192, "TN"), roof.square(8192, "TT"), roof.square(8192, dtype="fp32")):
            self.assertIn(extra, roof.isolated_cases(0))
            self.assertNotIn(extra, roof.isolated_cases(1))

    def test_nonsquare_layouts_and_copy(self):
        for layout in ("NN", "NT", "TN", "TT"):
            row = roof.run_case(roof.Case("test", "fp32", layout, (16, 48, 24)), CPU, 2, 1)
            self.assertTrue(row["verified"])
            self.assertAlmostEqual(row["tflops"] * row["ms"], 2 * 16 * 48 * 24 / 1e9)
        row = roof.run_case(roof.copies((1,))[0], CPU, 1, 1)
        self.assertAlmostEqual(row["gb_s"] * row["ms"], 2 * hw.MIB / 1e6)
        result = roof.burn_stats([dict(tflops=10), dict(tflops=9)])
        self.assertAlmostEqual(result["throttle_drift_pct"], -10)
        self.assertAlmostEqual(result["cov_pct"], 100 / 19)


class CollectiveTests(unittest.TestCase):
    def test_payload_and_bandwidth(self):
        self.assertEqual(comm.parse_bytes("4KiB"), 4096)
        self.assertEqual(comm.parse_bytes("1.5MiB"), 1572864)
        self.assertEqual(comm.parse_bytes("4GiB"), 4 * hw.GIB)
        self.assertIn(2 * PARAMETERS, comm.SIZES)
        self.assertEqual(round(4 * PARAMETERS / hw.MIB, 1), 471.3)
        self.assertIn(4 * PARAMETERS, comm.SIZES)
        for op, factor in zip(comm.OPS, (1.5, .75, .75, .75, 1.)):
            stats = comm.statistics(op, 1_000_000_000, [1., 2., 3.], 4)
            self.assertEqual(stats["p50_ms"], 2.)
            self.assertAlmostEqual(stats["p95_ms"], 2.9)
            self.assertEqual(stats["algbw_gb_s"], 500.)
            self.assertEqual(stats["busbw_gb_s"], factor * 500)

    def test_partitioned_collectives(self):
        world = 3
        for op in comm.OPS:
            payloads = [comm.Payload(op, 4096, torch.bfloat16, CPU, rank, world) for rank in range(world)]
            inputs = [p.src.clone() for p in payloads]
            for rank, payload in enumerate(payloads):
                if op == "all_reduce":
                    result = sum(inputs)
                elif op == "broadcast":
                    result = inputs[0]
                elif op == "all_gather":
                    result = torch.cat(inputs)
                elif op == "reduce_scatter":
                    result = sum(inputs).chunk(world)[rank]
                else:
                    result = torch.cat([x.chunk(world)[rank] for x in inputs])
                payload.dest.copy_(result)
                payload.check()
                payload.dest[-1] += 1
                with self.assertRaises(ArithmeticError):
                    payload.check()


class LaunchTests(unittest.TestCase):
    def test_scaling_plans_and_workers(self):
        runs = training.plans(4, 2, 16, "both", True)
        self.assertEqual([(r.name, r.world, r.accum) for r in runs],
                         [("single", 1, 16), ("strong", 8, 2), ("weak", 8, 16), ("dataset", 8, 16)])
        self.assertAlmostEqual(training.efficiency(100, 720, 8), 90)
        args = Namespace(device="cpu", precision="fp32", backend="gloo", plugin="math", smi_cmd=None,
                         steps=10, dataset_steps=60, timing_warmup=3, phase_profile_steps=2, micro_groups=1,
                         dataset_dir=Path("."), holdout_max_groups=1, resident_batches=4,
                         master_addr="host", master_port=12345, nnodes=2, node_rank=1)
        command = training.train_command(args, runs[0], 4, Path("x"), 0)
        self.assertEqual(command[0], sys.executable)
        self.assertIn("--resident-batches", command)
        self.assertNotIn("--dataset-dir", command)
        command = training.train_command(args, runs[-1], 4, Path("x"), 3)
        for token in ("--nnodes=2", "--node-rank=1", "--nproc-per-node=4", "--master-addr=host",
                      "--master-port=12348", "torch.distributed.run", "--dataset-dir", "--eval-holdout",
                      "--skip-checkpoint", "--skip-validation", "--phase-profile-steps"):
            self.assertIn(token, command)
        self.assertEqual(command[command.index("--steps") + 1], "60")
        self.assertNotIn("--resident-batches", command)
        self.assertIn("--standalone", hw.launcher(Namespace(nnodes=1, node_rank=0, master_port=12345), 2))
