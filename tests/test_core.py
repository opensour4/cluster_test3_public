import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import torch

from bench_core import (Layout, MaskedCrossEntropy, PowerFunctionEMA, build_model,
                        decode_values, encode_values, make_diffusion, prepare_step)
from bench_core.codec import BASELINE_TOKEN, BOOKEND, EOS, REPRESENTATIVES, TARGET_START, TOKEN_BINS, TOKEN_START
from bench_core.identities import fingerprint
from bench_core.interfaces import LossInputContext, ModelOutput
from evaluate import delta_metrics, row_rank_score
from fixture import load_fixture, make_fixture
from infer import group_seed, unmask_schedule
from model_config import (FEATURE_DIM, GROUP_SIZE, PARAMETERS, default_accumulation,
                          dense_model_flops_per_update, settings)
from runtime import file_sha256
from train import batch_for_draw, measure_batch, training_batch
import verify

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fixture.npz"
REF = json.loads((ROOT / "references/numeric.json").read_text())
CPU = torch.device("cpu")


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class CoreTests(unittest.TestCase):
    def test_full_geometry_and_permutation(self):
        with torch.device("meta"):
            model = build_model(settings())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 123_543_040)
        self.assertEqual(PARAMETERS, 123_543_040)
        self.assertEqual(model.config.attention_axes, ["L", "N"] * 6 + ["L"])
        self.assertEqual(model.num_patches, 580)
        self.assertEqual((model.layout.block_size, model.layout.seq_length), (18565, 18538))
        self.assertEqual(tuple(model.lm_head.weight.shape), (48, 640))
        self.assertTrue(torch.equal(model.feature_perm[model.feature_inv_perm], torch.arange(FEATURE_DIM)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.assertTrue(torch.equal(model.feature_perm, torch.randperm(FEATURE_DIM)))
        self.assertEqual((default_accumulation(1), default_accumulation(2)), (16, 8))
        with self.assertRaises(ValueError):
            default_accumulation(4)

    def test_flops(self):
        self.assertEqual(dense_model_flops_per_update(32768), 10_705_830_517_145_600)
        self.assertEqual(dense_model_flops_per_update(0), 0)
        self.assertEqual(dense_model_flops_per_update(1) * 256, dense_model_flops_per_update(256))
        with self.assertRaises(ValueError):
            dense_model_flops_per_update(-1)
        with self.assertRaises(ValueError):
            dense_model_flops_per_update(1, dict(settings(), attention_axes=["X"]))

    def test_fixture_arrays(self):
        hashes = {
            "cond_ids": "32103bf921c2c6e3b6f3b415ebcb44488dadbaff13e038c6399181fc84a9a73b",
            "base_mean": "e06b6b861f35b47ca257908441308eef5916328e149d5f5af623c77e19b9298d",
            "cond_mean": "84cf7674eae5b825cdf6b57bf9d63ef32eca175db918955644aaaa875db9beb6",
            "train_base": "a830b34c3b9afeffbf68e2fcd9b86c97570a767fc0ac54bad289d60df51a99f1",
            "train_cond": "d6d086cfbd06d6bacad769da7bb22c5c2ad47e8e41db0f95ad8a9270d987e33f",
            "eval_base": "51560f4528f54b1348d1185c0999dfc9bb363894449292b51d4f7f3cda0d1ec2",
            "eval_cond": "f90af4aa461b6b3eeef88ed837d982fca5d53b052456248f2d3dec8c9e5f365a",
        }
        actual = load_fixture(DATA)
        self.assertEqual({k: digest(v) for k, v in actual.items()}, hashes)
        for key, array in make_fixture(3407).items():
            if np.issubdtype(array.dtype, np.floating):
                self.assertEqual(array.dtype, actual[key].dtype)
                np.testing.assert_allclose(array, actual[key], rtol=1e-14, atol=1e-14)
            else:
                np.testing.assert_array_equal(array, actual[key], strict=True)
        self.assertEqual(REF["identity"]["data_sha256"], file_sha256(DATA))

    def test_codec(self):
        layout = Layout(GROUP_SIZE, FEATURE_DIM)
        self.assertEqual(layout.contract["schema"], "layout-v1")
        self.assertEqual((TOKEN_START, TOKEN_BINS, TARGET_START, BASELINE_TOKEN, BOOKEND, EOS),
                         (5, 48, 306, 305, 4, 1))
        self.assertEqual(layout.prefix_tokens(None).tolist(), [4, 4, 305, 4, 4])
        self.assertEqual(layout.prefix_tokens(3).tolist(), [4, 4, 309, 4, 4])
        np.testing.assert_array_equal(decode_values(np.arange(5, 53)), REPRESENTATIVES)
        np.testing.assert_array_equal(encode_values(REPRESENTATIVES), np.arange(5, 53))
        self.assertEqual(decode_values(encode_values([18, 19, 12000])).tolist(), [16, 20, 9999])
        for invalid in (-1, True, FEATURE_DIM):
            with self.assertRaises(ValueError):
                layout.prefix_tokens(invalid)
        for invalid in ([1.2], [-1]):
            with self.assertRaises(ValueError):
                encode_values(invalid)
        with self.assertRaises(ValueError):
            decode_values([4, 53])

    def test_draw_noise_and_grouping(self):
        data = load_fixture(DATA)
        layout = Layout(GROUP_SIZE, FEATURE_DIM)
        diffusion = make_diffusion(GROUP_SIZE)
        batch = batch_for_draw(data, layout, 1, 3407, CPU)
        inputs, ctx = prepare_step(batch, diffusion)
        expected = (
            "71b9b3a2242dd8557a2bbafb78c677fc22cafd9b4662017034ffa59a5ac1f223",
            "819f93e0535cccc64f08115e1d0fa4ed133c6914bd9000984d4cc41a552328b0",
            "6a2da49466b6846edd55d200f74928e075b68127173697d24a0e68bf4130d427",
            "5c519cf20028e6a501577a953fe35e8adfb46a25c5e1d308f9d6070bb82371d2",
            "9f0bff786077b8aa2a53b3a736a14ba6b82dee232b6f4c783668883b2efeee84")
        tensors = (batch.token_ids, batch.metadata["base_token_ids"], inputs.noisy_token_ids,
                   ctx.p_mask, ctx.mask_indices)
        self.assertEqual(tuple(digest(t.numpy()) for t in tensors), expected)
        np.testing.assert_allclose(diffusion._exp_peak_params, (11.512355322212873, 23.024249783712122,
                                                                 0.4999899918909021), rtol=1e-9)
        batch.metadata["sample_slot"][1] = 0
        with self.assertRaises(ValueError):
            prepare_step(batch, diffusion)
        packed = training_batch(data, layout, 0, 2, 3407, CPU)
        self.assertTrue((packed.token_ids[:128, 2] == BASELINE_TOKEN).all())
        self.assertEqual(measure_batch(packed, 4, 8, 2)["global_samples_per_update"], 8192)
        self.assertTrue(torch.equal(packed.token_ids[128:], batch.token_ids))

    def test_weighted_loss_includes_empty_samples(self):
        layout = Layout(2, 7)
        ids = torch.full((2, layout.block_size), 5, dtype=torch.long)
        ids[:, 2] = torch.tensor([BASELINE_TOKEN, TARGET_START])
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[0, 5] = True
        ctx = LossInputContext(ids, 5, layout.seq_length, mask, mask.float() / 4)
        logits = torch.zeros((1, 48), requires_grad=True)
        output = ModelOutput(logits, {"layout_sha256": layout.sha256, "is_logits_masked_only": True})
        value = MaskedCrossEntropy(layout).compute(ctx, output)
        self.assertAlmostEqual(value.loss.item(), np.log(48) * 4 / 8 / 2, places=6)
        self.assertEqual(value.metrics["cond_loss"], 0)
        value.loss.backward()
        self.assertLess(logits.grad[0, 0].item(), 0)
        ctx.p_mask.zero_()
        with self.assertRaises(ValueError):
            MaskedCrossEntropy(layout).compute(ctx, output)

    def test_ema_shadows(self):
        model = torch.nn.Linear(1, 1, bias=False)
        ema = PowerFunctionEMA(model=model, enabled=True, stds=[0.05, 0.10])
        ema.register(model)
        with torch.no_grad():
            model.weight.fill_(1)
            ema.update(current_num_samples=128, batch_size=128)
            model.weight.fill_(0)
            ema.update(current_num_samples=256, batch_size=128)
        for power, shadow in zip(ema._powers, ema.shadow_params):
            self.assertAlmostEqual(shadow["weight"].item(), 0.5**power, places=6)

    def test_reverse_and_metrics(self):
        self.assertEqual(group_seed(3407, 3, 0, 128), 3147888069830400777)
        self.assertEqual(unmask_schedule(4, FEATURE_DIM, CPU).tolist(), [1411, 4017, 6013, 7092])
        self.assertEqual(unmask_schedule(5, 3, CPU).tolist(), [1, 1, 1, 0, 0])
        base = np.ones(5)
        truths = np.asarray([[1, 1, 2, 1, 2], [1, 1, 1, 2, 1]])
        targets = np.array([0, 1])
        self.assertEqual(delta_metrics(truths[0], truths[0], base, 0)["rel_err"], 0)
        self.assertEqual(delta_metrics(base, truths[1], base, 1)["rel_err"], 1)
        indexed = delta_metrics([3, 1, 2, 1, 2], truths[0], base, 0)
        self.assertEqual(indexed["indexed_pred_mean"], 3)
        self.assertEqual(indexed["indexed_ref_mean"], 1)
        self.assertEqual(indexed["rel_err"], 0)
        self.assertGreater(indexed["rel_err_full"], 0)
        self.assertGreater(indexed["ref_energy"], 0)
        self.assertEqual(row_rank_score(truths, truths, base, targets)["mean"], 1)
        tied = row_rank_score(np.ones_like(truths), truths, base, targets)
        self.assertEqual(tied["mean"], 0.5)
        self.assertEqual(tied["zero_pred_rows"], 2)
        self.assertEqual(tied["zero_ref_rows"], 0)
        with self.assertRaises(ValueError):
            delta_metrics(base, base, base, 0)

    def test_numeric_reference(self):
        self.assertEqual(fingerprint(REF["values"]),
                         "1e615e4449c389bdb0fb50c283bf0a643cefe4befc7f4d6378948a0fc3e7a1a4")
        self.assertEqual(verify.check_token_sampling(CPU)["observed"], REF["gumbel_tokens"])
        for precision, expected in REF["values"].items():
            wrong = {**expected, "loss": expected["loss"] + 1}
            self.assertFalse(verify.compare(wrong, expected, precision)["loss"]["pass"])
            with self.assertRaises(ValueError):
                verify.compare({**expected, "loss": float("nan")}, expected, precision)

    def test_full_cpu_replay(self):
        cmd = [sys.executable, "verify.py", "--device", "cpu", "--precision", "fp32"]
        result = subprocess.run(cmd, text=True, capture_output=True, cwd=ROOT,
                                env={**os.environ, "OMP_NUM_THREADS": "4"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record = json.loads(result.stdout.splitlines()[-1])
        self.assertTrue(record["pass"])
        self.assertEqual(record["checks"]["token_sampling"]["observed"], [5, 52, 17, 36])
