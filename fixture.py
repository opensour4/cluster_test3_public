"""Create the benchmark fixture."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model_config import GROUP_SIZE, FEATURE_DIM

COND_IDS = (3, 11)


def make_fixture(seed=3407):
    rng = np.random.default_rng(seed)
    feature_dim, samples = FEATURE_DIM, GROUP_SIZE
    targets = np.array(COND_IDS, dtype=np.int64)
    base = rng.uniform(0.3, 4.5, size=feature_dim)
    truth = np.tile(base, (len(targets), 1))
    for i, target in enumerate(targets):
        truth[i, target] *= 0.5
        truth[i, i::4] *= 1.6
    train_rates = np.concatenate([truth, base[None, :]])
    return dict(cond_ids=targets, base_mean=base, cond_mean=truth,
                train_base=rng.poisson(base, size=(samples, feature_dim)).astype(np.uint16),
                train_cond=rng.poisson(train_rates[:, None, :],
                                        size=(len(train_rates), samples, feature_dim)).astype(np.uint16),
                eval_base=rng.poisson(base, size=(samples, feature_dim)).astype(np.uint16),
                eval_cond=rng.poisson(truth[:, None, :],
                                       size=(len(targets), samples, feature_dim)).astype(np.uint16))


def load_fixture(path):
    with np.load(path, allow_pickle=False) as archive:
        expected = {"cond_ids", "base_mean", "cond_mean", "train_base",
                    "train_cond", "eval_base", "eval_cond"}
        if set(archive.files) != expected or len(archive.files) != len(expected):
            raise ValueError("Unexpected fixture arrays")
        data = {key: archive[key] for key in archive.files}
    targets, base_ref, means = data["cond_ids"], data["base_mean"], data["cond_mean"]
    if (base_ref.shape != (FEATURE_DIM,) or targets.dtype.kind not in "iu" or not np.array_equal(targets, COND_IDS)
            or base_ref.dtype != np.float64 or means.dtype != np.float64
            or means.shape != (len(targets), len(base_ref))
            or any((a < 0).any() or not np.isfinite(a).all() for a in (base_ref, means))):
        raise ValueError("Invalid fixture IDs or means")
    for split, extra in (("train", 1), ("eval", 0)):
        b, y = data[f"{split}_base"], data[f"{split}_cond"]
        if (b.shape != (GROUP_SIZE, FEATURE_DIM)
                or y.shape != (len(targets) + extra, *b.shape)
                or b.dtype != np.uint16 or y.dtype != np.uint16):
            raise ValueError(f"Invalid {split} arrays")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **make_fixture())
