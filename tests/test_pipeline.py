from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import check_run
from bench_core import MaskedCrossEntropy, build_model, make_diffusion, prepare_step
from benchmarks.bench_layers import LayerTimer, PARTS
import evaluate
from fixture import load_fixture
import infer
from model_config import settings
import train

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fixture.npz"


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = dict(settings(), n_embd=16, n_head=2, intermediate_size=32, feature_dim=65)
        cls.data = {k: v[..., :65] for k, v in load_fixture(DATA).items()}
        cls.size = sum(t.numel() for t in build_model(cls.cfg).parameters())

    def run_training(self, path, *flags):
        args = train.parse_args(["--data", str(DATA), "--device", "cpu", "--precision", "fp32",
                                 "--steps", "3", "--accum", "2", "--timing-warmup", "1",
                                 "--output", str(path / "checkpoint.pt"), "--summary-json",
                                 str(path / "summary.json"), *flags])
        with (patch.multiple(train, PARAMETERS=self.size, settings=lambda: self.cfg,
                             load_fixture=lambda _: self.data), (path / "train.log").open("w") as log,
              redirect_stdout(log)):
            result = train.train(args, CPU, 0, 1, None)
        self.assertEqual(result, json.loads((path / "summary.json").read_text()))
        self.assertEqual(result["steady_steps"], 2)
        self.assertEqual(result["global_samples_per_update"], 256)
        return result

    def test_diagnostics_do_not_change_checkpoint_or_schedule(self):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            a = self.run_training(Path(first))
            b = self.run_training(Path(second), "--phase-profile-steps", "1")
            self.assertIsNone(a["phase_ms"])
            self.assertEqual(set(b["phase_ms"]), set(train.PHASES))
            self.assertEqual(b["phase_ms"]["ddp_sync_ms"], 0)
            self.assertEqual(b["rank_spread_pct"], 0)
            self.assertGreater(b["phase_ms"]["fwd_bwd_ms"], 0)
            self.assertEqual(a["loss"], b["loss"])
            self.assertAlmostEqual(a["loss"], 3.922715187072754, places=5)
            self.assertAlmostEqual(a["validation_loss"], 3.90352463722229, places=5)
            ckpts = [torch.load(Path(d) / "checkpoint.pt", map_location="cpu", weights_only=True)
                     for d in (first, second)]
            for key in ("model", "ema"):
                self.assertEqual(len(ckpts[0][key]), 98)
                for name, tensor in ckpts[0][key].items():
                    self.assertTrue(torch.equal(tensor, ckpts[1][key][name]))
            records = list(check_run.training_records(Path(second) / "train.log"))
            steps = [r for r in records if r["stage"] == "train"]
            self.assertEqual([r["step"] for r in steps], [1, 2, 3])
            self.assertAlmostEqual(steps[-1]["lr"], 6e-7)

    def test_resident_updates_skip_artifacts(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            result = self.run_training(path, "--resident-batches", "2", "--skip-checkpoint", "--skip-validation")
            self.assertFalse((path / "checkpoint.pt").exists())
            self.assertIsNone(result["validation_loss"])
            self.assertEqual(result["resident_batches"], 2)
            self.assertGreater(result["head_update_max"], 0)

    def test_inference_evaluation_and_receipt_binding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_training(root)
            args = type("Args", (), dict(checkpoint=root / "checkpoint.pt", data=DATA, steps=4, seed=3407,
                                        precision="fp32", output=root / "predictions.npz"))()
            with (patch.multiple(infer, PARAMETERS=self.size, settings=lambda: self.cfg,
                                 load_fixture=lambda _: self.data),
                  patch.multiple(check_run, PARAMETERS=self.size, settings=lambda: self.cfg),
                  patch.object(evaluate, "load_fixture", return_value=self.data)):
                binding, shape = infer.infer(args, CPU)
                self.assertEqual(shape, [2, 128, 65])
                self.assertEqual(binding["weights"], "ema-0.05")
                metrics = evaluate.evaluate(DATA, args.output)
                self.assertTrue(np.isfinite(metrics["macro_rel_err"]))
                path = root / "metrics.json"
                path.write_text(json.dumps(metrics))
                receipt = check_run.check_run(root, DATA)
                self.assertEqual(receipt["shape"], shape)
                self.assertEqual(receipt["macro_rel_err"], metrics["macro_rel_err"])
                path.write_text(json.dumps({**metrics, "macro_rel_err": 0.0}))
                with self.assertRaises(ValueError):
                    check_run.check_run(root, DATA)

    def test_exclusive_layer_hooks_preserve_gradients(self):
        model = build_model(self.cfg)
        batch = train.batch_for_draw(self.data, model.layout, 1, 3407, CPU)
        inputs, ctx = prepare_step(batch, make_diffusion(128))
        criterion = MaskedCrossEntropy(model.layout)
        loss = train.prepared_loss(model, inputs, ctx, criterion, CPU, "fp32")
        loss.backward()
        grads = [p.grad.detach().clone() for p in model.parameters()]
        with LayerTimer(model, CPU) as timer:
            observed = timer.microstep(inputs, ctx, criterion, "fp32")
        self.assertEqual(observed, loss.item())
        for grad, param in zip(grads, model.parameters()):
            self.assertTrue(torch.equal(grad, param.grad))
        rows = timer.report()["breakdown"]
        self.assertEqual([r["part"] for r in rows], list(PARTS))
        self.assertEqual([r["instances"] for r in rows[:6]], [1, 7, 6, 13, 13, 1])
        self.assertAlmostEqual(sum(r["share_pct"] for r in rows), 100)
        self.assertTrue(all(r["forward_ms"] > 0 and r["backward_ms"] > 0 for r in rows))
