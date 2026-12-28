import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

import run_suite

ROOT = Path(__file__).resolve().parents[1]


class SuiteTests(unittest.TestCase):
    def test_cli_flags(self):
        scripts = ["train.py", "infer.py", "verify.py", "run_suite.py", "run_all.sh", "smoke.sh"]
        scripts.extend(sorted(str(p.relative_to(ROOT)) for p in (ROOT / "benchmarks").glob("bench_*.py")))
        for name in scripts:
            program = ["bash"] if name.endswith(".sh") else [sys.executable]
            text = subprocess.check_output([*program, name, "--help"], text=True, cwd=ROOT,
                                           env={**os.environ, "PYTHON": sys.executable})
            for flag in ("--device", "--plugin", "--backend", "--smi-cmd"):
                self.assertIn(flag, text, name)

    def test_multinode_commands(self):
        args = run_suite.parse_args(["--mode", "full", "--nnodes", "2", "--node-rank", "1",
                                     "--nproc-per-node", "4", "--master-addr", "root", "--master-port", "8500",
                                     "--stages", "env,comm", "layers", "train", "--dataset-dir", "pack"])
        self.assertEqual(args.stages, ["env", "comm", "layers", "train"])
        self.assertTrue(args.run_id.endswith("_node1"))
        command = run_suite.command(args, "comm", 4, Path("comm.json"))
        self.assertIn("--nnodes=2", command)
        self.assertIn("--node-rank=1", command)
        self.assertIn("--master-addr=root", command)
        self.assertIn("--master-port=8500", command)
        command = run_suite.command(args, "train", 4, Path("train.json"))
        self.assertIn("--scaling", command)
        self.assertIn("--dataset-dir", command)
        self.assertIn("--phase-profile-steps", command)
        self.assertIn("--steps", run_suite.command(args, "layers", 4, Path("layers.json")))
        standard = run_suite.parse_args(["--mode", "standard"])
        self.assertEqual(tuple(standard.stages), run_suite.STAGES)
        self.assertNotIn("--smoke", run_suite.command(standard, "roofline", 1, Path("r.json")))

    def test_quick_bundle(self):
        with TemporaryDirectory() as tmp:
            cmd = ["bash", "run_all.sh", "--device", "cpu", "--precision", "fp32", "--backend", "gloo",
                   "--plugin", "math", "--mode", "quick", "--run-id", "smoke", "--output-dir", tmp,
                   "--health-cmd", "echo ready", "--burnin-seconds", "0.15", "--smi-cmd", "echo sample"]
            result = subprocess.run(cmd, text=True, capture_output=True, cwd=ROOT,
                                    env={**os.environ, "PYTHON": sys.executable})
            self.assertEqual(result.returncode, 0, result.stderr)
            root = Path(tmp) / "smoke"
            summary = json.loads((root / "suite_summary.json").read_text())
            self.assertTrue(summary["success"])
            self.assertEqual(set(summary["stages"]), {"env", "roofline", "comm"})
            for stage in summary["stages"]:
                self.assertGreater((root / f"{stage}.log").stat().st_size, 0)
                receipt = json.loads((root / f"{stage}.json").read_text())
                self.assertEqual(receipt["stage"], stage)
                self.assertTrue(receipt["telemetry"])
            env = json.loads((root / "env.json").read_text())
            self.assertEqual(env["health"]["stdout"].strip(), "ready")
            roof = json.loads((root / "roofline.json").read_text())
            self.assertTrue(roof["simultaneous"][0]["burnin"]["windows"])
            comm = json.loads((root / "comm.json").read_text())
            self.assertTrue(comm["local_only"])
            self.assertEqual(len(comm["results"]), 10)
            self.assertTrue(all(r["verified"] and r["busbw_gb_s"] is None for r in comm["results"]))
            sums = (root / "SHA256SUMS.txt").read_text().splitlines()
            self.assertEqual(len(sums), 7)
            with tarfile.open(Path(tmp) / "bundle_smoke.tar.gz") as archive:
                self.assertEqual(set(archive.getnames()), {f"smoke/{p.name}" for p in root.iterdir()})
                for line in sums:
                    digest, name = line.split("  ", 1)
                    data = archive.extractfile("smoke/" + name).read()
                    self.assertEqual(data, (root / name).read_bytes())
                    self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_failure_receipt(self):
        with TemporaryDirectory() as tmp:
            cmd = [sys.executable, "run_suite.py", "--device", "cpu", "--stages", "roofline",
                   "--run-id", "failed", "--output-dir", tmp, "--burnin-seconds", "-1"]
            result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            summary = json.loads((Path(tmp) / "failed/suite_summary.json").read_text())
            self.assertFalse(summary["success"])
            self.assertFalse(summary["stages"]["roofline"]["success"])
            self.assertTrue((Path(tmp) / "bundle_failed.tar.gz").is_file())
