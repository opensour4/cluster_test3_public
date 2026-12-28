from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evaluate import evaluate
from fixture import COND_IDS
from model_config import GROUP_SIZE, FEATURE_DIM
from runtime import file_sha256


class PredictionChecks(unittest.TestCase):
    data_path = Path(__file__).resolve().parents[1] / "data/fixture.npz"

    def setUp(self):
        self.values = np.zeros((len(COND_IDS), GROUP_SIZE, FEATURE_DIM), dtype=np.uint32)
        samples = np.arange(GROUP_SIZE)
        for index in range(len(COND_IDS)):
            self.values[index, samples, samples] = 1
            self.values[index, samples, GROUP_SIZE + (samples + index) % GROUP_SIZE] = 1

    def evaluate_values(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.npz"
            np.savez(path, values=self.values, cond_ids=COND_IDS, data_sha256=file_sha256(self.data_path),
                     checkpoint_sha256="0" * 64, checkpoint_step=1, weights="ema-0.05",
                     device="cpu", precision="fp32", steps=4, seed=123)
            return evaluate(self.data_path, path)

    def test_sparse_distinct_rows_pass(self):
        report = self.evaluate_values()
        self.assertEqual(report["shape"], list(self.values.shape))

    def test_all_zero_outputs_fail(self):
        self.values.fill(0)
        with self.assertRaisesRegex(ValueError, "constant predictions"):
            self.evaluate_values()

    def test_constant_nonzero_block_fails(self):
        self.values[1].fill(4)
        with self.assertRaisesRegex(ValueError, "constant predictions"):
            self.evaluate_values()

    def test_repeated_block_fails(self):
        self.values[1] = self.values[0]
        with self.assertRaisesRegex(ValueError, "predictions for target"):
            self.evaluate_values()

    def test_duplicate_rows_within_block_fail(self):
        self.values[0, 1] = self.values[0, 0]
        with self.assertRaisesRegex(ValueError, "Duplicate prediction rows"):
            self.evaluate_values()

    def test_duplicate_rows_across_blocks_fail(self):
        self.values[1, 2] = self.values[0, 3]
        with self.assertRaisesRegex(ValueError, "Duplicate prediction rows"):
            self.evaluate_values()
