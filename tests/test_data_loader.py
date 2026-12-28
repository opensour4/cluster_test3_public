from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from bench_core import SequenceBatch, make_diffusion, prepare_step
from bench_core.codec import BASELINE_TOKEN, TARGET_START
from data_loader import FIXED_MASK_SCHEMA, MANIFEST, TokenPack, move_batch, reindex
from model_config import FEATURE_DIM, GROUP_SIZE
import train
from train import evaluate_holdout, parse_args, training_batch

CPU = torch.device("cpu")


def make_pack(path):
    (path / "manifest.json").write_text(json.dumps(MANIFEST))
    ids = np.array([3, 11], dtype=np.int64)
    for split in ("train", "eval"):
        np.save(path / f"{split}_cond_ids.npy", ids)
    for name, dims in (("train_base", (2, 136)), ("train_cond", (2, 2, 140)),
                       ("eval_base", (128,)), ("eval_cond", (2, 257))):
        array = np.lib.format.open_memmap(path / f"{name}.npy", mode="w+", dtype=np.uint8,
                                         shape=(*dims, FEATURE_DIM))
        array[:] = np.arange(dims[-1])[:, None] % 45 + 5
        array[..., 0] = 5 if name.endswith("base") else 10
        if name.startswith("train"):
            array[1, ..., 0] += 1
        if name == "eval_cond":
            array[1, ..., 0] += 1
            array[:, -1] = 52
        array.flush()


class PackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        make_pack(self.path)
        self.pack = TokenPack(self.path)

    def test_schema_labels(self):
        self.assertEqual(MANIFEST["schema"], "pack-v1")
        self.assertEqual(FIXED_MASK_SCHEMA, "fixed-eval-v1")

    def test_read_only_and_deterministic(self):
        for key in ("train_base", "train_cond", "train_cond_ids", "eval_base", "eval_cond", "eval_cond_ids"):
            array = getattr(self.pack, key)
            self.assertIsInstance(array, np.memmap)
            self.assertFalse(array.flags.writeable)
        for draw in (0, 1, 21, 123, 466):
            a = self.pack.batch_for_draw(draw)
            b = self.pack.batch_for_draw(draw)
            self.assertIsInstance(a, SequenceBatch)
            self.assertTrue(torch.equal(a.token_ids, b.token_ids))
            self.assertTrue(all(torch.equal(t, b.metadata[k]) for k, t in a.metadata.items()))
            self.assertEqual(a.token_ids.shape, (128, 18565))
            rng = np.random.default_rng([3407, draw, 0])
            cond = int(rng.integers(2))
            base = draw == 0 or (draw > 1 and rng.random() < 0.1)
            shard = int(rng.integers(2))
            target = BASELINE_TOKEN if base else TARGET_START + (3, 11)[cond]
            self.assertTrue((a.token_ids[:, 2] == target).all())
            self.assertTrue((a.token_ids[:, 5] == shard + (5 if base else 10)).all())
            self.assertTrue((a.metadata["base_token_ids"][:, 0] == shard + 5).all())
            self.assertTrue(torch.equal(a.metadata["global_sample_draw"], draw * GROUP_SIZE + torch.arange(128)))
            self.assertTrue(a.metadata["eligible_mask"][:, 5:18538].all())
            self.assertTrue((a.token_ids[:, 18538:] == 1).all())

    def test_training_batch_into_diffusion(self):
        batch = training_batch(self.pack, self.pack.layout, 0, 2, 3407, CPU)
        self.assertIs(move_batch(batch, CPU), batch)
        other = reindex(batch, 42, GROUP_SIZE)
        self.assertIs(batch.token_ids, other.token_ids)
        self.assertEqual(other.metadata["set_id"].unique().tolist(), [42, 43])
        inputs, ctx = prepare_step(other, make_diffusion(128))
        self.assertTrue(torch.equal(inputs.metadata["base_token_ids"], batch.metadata["base_token_ids"]))
        self.assertTrue(torch.equal(ctx.token_ids, batch.token_ids))
        self.assertEqual(ctx.p_mask[:, 5].unique().numel(), 2)
        self.assertFalse(ctx.mask_indices[:, :5].any())
        self.assertTrue((inputs.noisy_token_ids[ctx.mask_indices] == self.pack.layout.mask_token).all())

    def test_holdout_order_and_masks(self):
        self.assertEqual(self.pack.holdout_groups, 4)
        for index in range(4):
            batch = self.pack.holdout_batch(index)
            rows = self.pack.eval_cond[index // 2, (index % 2) * 128:(index % 2 + 1) * 128]
            np.testing.assert_array_equal(batch.token_ids[:, 5:18538].numpy(), rows)
        with self.assertRaises(IndexError):
            self.pack.holdout_batch(4)
        model = torch.nn.Linear(1, 1).train()
        masks = []

        def probe(net, batch, diffusion, criterion, seed, device, precision):
            self.assertFalse(net.training)
            self.assertFalse(torch.is_grad_enabled())
            _, ctx = prepare_step(batch, diffusion, seed)
            masks.append(ctx.mask_indices)
            return batch.metadata["set_id"][0].float()

        with patch("train.forward_loss", side_effect=probe):
            full = evaluate_holdout(model, self.pack, make_diffusion(128), None, CPU, "fp32")
            partial = evaluate_holdout(model, self.pack, make_diffusion(128), None, CPU, "fp32", max_groups=1)
        self.assertTrue(model.training)
        self.assertEqual(full["holdout_loss"], 1.5)
        self.assertEqual(full["holdout_samples"], 512)
        self.assertEqual(full["holdout_conditions"], 2)
        self.assertGreater(full["holdout_seconds"], 0)
        self.assertEqual(full["fixed_mask_schema"], FIXED_MASK_SCHEMA)
        self.assertEqual(partial["holdout_samples"], 128)
        self.assertEqual(partial["holdout_conditions"], 1)
        self.assertTrue(torch.equal(masks[0], masks[-1]))
        self.assertFalse(torch.equal(masks[0], masks[1]))

    def test_pack_update_and_holdout_with_real_loss(self):
        cfg = dict(train.settings(), n_embd=8, n_head=1, intermediate_size=16)
        size = sum(p.numel() for p in train.build_model(cfg).parameters())
        args = parse_args(["--dataset-dir", str(self.path), "--eval-holdout", "--holdout-max-groups", "2",
                           "--precision", "fp32", "--steps", "1", "--accum", "1",
                           "--skip-checkpoint", "--skip-validation"])
        with patch.multiple(train, PARAMETERS=size, settings=lambda: cfg), redirect_stdout(io.StringIO()):
            summary = train.train(args, CPU, 0, 1, None)
        self.assertEqual(summary["holdout_samples"], 256)
        self.assertEqual(summary["holdout_conditions"], 1)
        self.assertGreater(summary["head_update_max"], 0)
        self.assertAlmostEqual(summary["holdout_loss"], 3.9384546279907227, places=4)

    def test_reject_invalid_manifest_ids_and_dtype(self):
        for key in MANIFEST:
            (self.path / "manifest.json").write_text(json.dumps({**MANIFEST, key: -1}))
            with self.assertRaises(ValueError):
                TokenPack(self.path)
        (self.path / "manifest.json").write_text(json.dumps(MANIFEST))
        for invalid in (np.array([-1, 3]), np.array([1, FEATURE_DIM]), np.array([1, 2], dtype=np.int32),
                        np.array([1]), np.array([[2, 3]])):
            np.save(self.path / "train_cond_ids.npy", invalid)
            with self.assertRaises(ValueError):
                TokenPack(self.path)

    def test_invalid_matrix_and_values(self):
        array = np.load(self.path / "eval_cond.npy", mmap_mode="r+")
        for token in (4, 53):
            array[0, 0, 0] = token
            array.flush()
            with self.assertRaises(ValueError):
                self.pack.holdout_batch(0)
        np.save(self.path / "train_base.npy", np.empty((1, 127, FEATURE_DIM), np.uint8))
        with self.assertRaises(ValueError):
            TokenPack(self.path)

    def test_cli_validation(self):
        args = parse_args(["--dataset-dir", str(self.path), "--eval-holdout", "--holdout-max-groups", "1"])
        self.assertEqual(args.accum, 16)
        self.assertEqual(args.phase_profile_steps, 0)
        self.assertEqual(parse_args([]).data, Path("data/fixture.npz"))
        for bad in (["--eval-holdout"], ["--timing-warmup", "3"], ["--resident-batches", "-1"],
                    ["--holdout-max-groups", "0"], ["--data", "a", "--dataset-dir", "b"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parse_args(bad)
