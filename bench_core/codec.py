"""Token layout and conversion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from .identities import fingerprint


DEFAULT_WIDTH = 4096
REPRESENTATIVES = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    20, 24, 30, 37, 45, 56, 68, 84, 104, 128, 157, 193, 238,
    293, 361, 444, 546, 672, 827, 1018, 1253, 1543, 1899, 2337,
    2876, 3540, 4357, 5363, 6601, 8124, 9999,
)
TOKEN_START, TOKEN_BINS = 5, 48
TARGET_START, BASELINE_TOKEN, BOOKEND, EOS = 306, 305, 4, 1
MODEL_METADATA = frozenset({"base_token_ids", "base_available", "set_id",
                            "source_group_id", "mask_indices"})


@dataclass(frozen=True)
class Layout:
    group_size: int
    feature_dim: int = DEFAULT_WIDTH
    prefix: int = 5
    patch_size: int = 32
    target_start: int = TARGET_START
    baseline_token: int = BASELINE_TOKEN
    bookend: int = BOOKEND
    eos: int = EOS

    def __post_init__(self):
        if (isinstance(self.feature_dim, bool) or not isinstance(self.feature_dim, int)
                or not 1 <= self.feature_dim <= 65536 or self.prefix != 5 or self.patch_size != 32):
            raise ValueError("Invalid layout dimensions")
        if (isinstance(self.group_size, bool) or not isinstance(self.group_size, int)
                or self.group_size < 2 or self.group_size > 512 or 512 % self.group_size):
            raise ValueError("Invalid group_size")

    @property
    def seq_length(self):
        return self.prefix + self.feature_dim

    @property
    def block_size(self):
        return self.seq_length + max(1, (-self.feature_dim) % self.patch_size)

    @property
    def vocabulary(self):
        return self.target_start + self.feature_dim

    @property
    def padded_vocabulary(self):
        return ((self.vocabulary + 63) // 64) * 64

    @property
    def mask_token(self):
        return self.padded_vocabulary

    @property
    def contract(self):
        return {"schema": "layout-v1", **asdict(self),
                "seq_length": self.seq_length, "block_size": self.block_size,
                "vocabulary": self.vocabulary, "padded_vocabulary": self.padded_vocabulary,
                "mask_token": self.mask_token, "token_start": TOKEN_START,
                "representatives": list(REPRESENTATIVES), "token_encoding": "nearest_ties_lower",
                "overflow": "saturate_9999", "background_embedding": False}

    @property
    def sha256(self):
        return fingerprint(self.contract)

    def prefix_tokens(self, cond_id):
        if cond_id is not None and (isinstance(cond_id, (bool, np.bool_))
                or not isinstance(cond_id, (int, np.integer)) or not 0 <= cond_id < self.feature_dim):
            raise ValueError("Expected a valid cond_id or None")
        target = self.baseline_token if cond_id is None else self.target_start + int(cond_id)
        return np.asarray([self.bookend, self.bookend, target, self.bookend, self.bookend], dtype=np.int64)


def encode_values(values):
    values = np.asarray(values)
    if values.dtype.kind not in "ui" or np.any(values < 0):
        raise ValueError("Values must be nonnegative integers")
    bounded = np.minimum(values, 9999).astype(np.int64)
    reps = np.asarray(REPRESENTATIVES)
    return (TOKEN_START + np.searchsorted(reps[1:] + reps[:-1], 2 * bounded, side="left")).astype(np.uint8)


def decode_values(tokens):
    ids = np.asarray(tokens)
    if ids.dtype.kind not in "ui" or np.any((ids < TOKEN_START) | (ids >= TOKEN_START + TOKEN_BINS)):
        raise ValueError("Token ID out of range")
    return np.asarray(REPRESENTATIVES, dtype=np.uint32)[ids.astype(np.int64) - TOKEN_START]
