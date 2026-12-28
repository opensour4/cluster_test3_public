"""Load memory-mapped data packs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from bench_core import Layout, SequenceBatch, TOKEN_BINS, TOKEN_START
from model_config import FEATURE_DIM, GROUP_SIZE

SCHEMA = "pack-v1"
MANIFEST = dict(schema=SCHEMA, feature_dim=FEATURE_DIM, group_size=GROUP_SIZE,
                token_start=TOKEN_START, token_bins=TOKEN_BINS)
FIXED_MASK_SCHEMA = "fixed-eval-v1"
HOLDOUT_SEED = 3408


def sequence_batch(layout, target, base, values, draw, device):
    n = layout.group_size
    ids = torch.full((n, layout.block_size), layout.eos, dtype=torch.long, device=device)
    ids[:, :layout.prefix] = torch.as_tensor(layout.prefix_tokens(target), device=device)
    body = slice(layout.prefix, layout.seq_length)
    ids[:, body] = torch.as_tensor(values, device=device)
    eligible = torch.zeros_like(ids, dtype=torch.bool)
    eligible[:, body] = True
    groups = torch.full((n,), draw, dtype=torch.long, device=device)
    slots = torch.arange(n, device=device)
    base_ids = torch.as_tensor(base.astype(np.int64), device=device)
    return SequenceBatch(ids, layout.prefix, layout.seq_length, {
        "base_token_ids": base_ids, "base_available": torch.ones_like(base_ids, dtype=torch.bool),
        "eligible_mask": eligible, "set_id": groups, "source_group_id": groups.clone(),
        "sample_slot": slots, "global_sample_draw": groups * n + slots})


def move_batch(batch, device):
    if batch.token_ids.device == device:
        return batch
    return SequenceBatch(batch.token_ids.to(device), batch.condition_prefix_length, batch.seq_length,
                         {k: t.to(device) for k, t in batch.metadata.items()})


def reindex(batch, first_draw, group_size):
    """Update IDs without copying the batch."""
    meta = batch.metadata.copy()
    row = torch.arange(len(batch.token_ids), device=batch.token_ids.device)
    groups = row // group_size + first_draw
    meta.update(set_id=groups, source_group_id=groups, global_sample_draw=first_draw * group_size + row)
    return SequenceBatch(batch.token_ids, batch.condition_prefix_length, batch.seq_length, meta)


def check_tokens(block):
    if block.min() < TOKEN_START or block.max() >= TOKEN_START + TOKEN_BINS:
        raise ValueError("Token ID out of range")
    return block


class TokenPack:
    """Validate each block on access."""

    def __init__(self, path):
        self.path = Path(path)
        self.manifest_path = self.path / "manifest.json"
        info = json.loads(self.manifest_path.read_text())
        if not isinstance(info, dict) or any(info.get(k) != v or type(info[k]) is not type(v)
                                             for k, v in MANIFEST.items()):
            raise ValueError("Invalid pack manifest")
        self.layout = Layout(group_size=GROUP_SIZE, feature_dim=FEATURE_DIM)
        for split, dims in (("train", 3), ("eval", 2)):
            base = self._map(split + "_base", dims)
            cond = self._map(split + "_cond", dims + 1)
            ids = self._map(split + "_cond_ids", 1)
            if (len(ids) != cond.shape[-3] or ids.min() < 0 or ids.max() >= FEATURE_DIM
                    or (split == "train" and len(base) != len(cond))):
                raise ValueError(f"Inconsistent {split} shards or IDs")
        self.groups_per_condition = self.eval_cond.shape[1] // GROUP_SIZE
        self.holdout_groups = len(self.eval_cond_ids) * self.groups_per_condition

    def _map(self, name, dims):
        array = np.load(self.path / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        dtype = np.int64 if dims == 1 else np.uint8
        if (not isinstance(array, np.memmap) or array.dtype != dtype or array.ndim != dims
                or min(array.shape) < 1 or (dims > 1 and (array.shape[-1] != FEATURE_DIM
                                                        or array.shape[-2] < GROUP_SIZE))):
            raise ValueError(f"Invalid shape or dtype for {name}")
        setattr(self, name, array)
        return array

    def batch_for_draw(self, draw, seed=3407, device="cpu", *, validation=False):
        rng = np.random.default_rng([seed, draw, int(validation)])
        if validation:
            return self.holdout_batch(draw % self.holdout_groups, device, seed=seed)
        index = int(rng.integers(len(self.train_cond_ids)))
        use_base = draw == 0 or (draw > 1 and rng.random() < 0.1)
        shard = int(rng.integers(len(self.train_base)))
        base = self.train_base[shard]
        source = base if use_base else self.train_cond[shard, index]
        target = None if use_base else self.train_cond_ids[index]
        b = base[rng.choice(len(base), size=GROUP_SIZE, replace=False)]
        y = source[rng.choice(len(source), size=GROUP_SIZE, replace=False)]
        return sequence_batch(self.layout, target, check_tokens(b), check_tokens(y), draw, device)

    def holdout_batch(self, index, device="cpu", *, seed=HOLDOUT_SEED):
        if not 0 <= index < self.holdout_groups:
            raise IndexError(index)
        condition, group = divmod(index, self.groups_per_condition)
        rng = np.random.default_rng([seed, index, 1])
        base = self.eval_base[rng.choice(len(self.eval_base), size=GROUP_SIZE, replace=False)]
        start = group * GROUP_SIZE
        values = self.eval_cond[condition, start:start + GROUP_SIZE]
        # Copy the read-only slice before conversion.
        return sequence_batch(self.layout, self.eval_cond_ids[condition], check_tokens(base),
                              check_tokens(values).copy(), index, device)
