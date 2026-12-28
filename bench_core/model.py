"""Model setup and execution."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .codec import TOKEN_BINS, TOKEN_START, Layout, MODEL_METADATA
from .interfaces import ModelOutput
from .layers import Block, RMSNorm, SelfAttention, rotary_cache


@dataclass(frozen=True)
class Settings:
    feature_dim: int
    group_size: int
    n_layer: int
    n_embd: int
    n_head: int
    intermediate_size: int
    attention_axes: tuple
    attn_module: str = "SDPA"

    def __post_init__(self):
        if (self.attn_module != "SDPA" or self.n_head <= 0 or self.n_embd <= 0
                or self.n_embd % (2 * self.n_head) or self.intermediate_size <= 0):
            raise ValueError("Invalid model settings")
        if (self.n_layer < 1 or len(self.attention_axes) != self.n_layer
                or set(self.attention_axes) - {"L", "N"}):
            raise ValueError("Invalid layer configuration")


class TokenModel(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.config = settings
        self.layout = Layout(group_size=settings.group_size, feature_dim=settings.feature_dim)
        layout, width = self.layout, settings.n_embd
        self.feature_pad = (-layout.feature_dim) % layout.patch_size
        self.num_patches = (layout.feature_dim + self.feature_pad) // layout.patch_size
        self.lm_head = nn.Linear(width, layout.padded_vocabulary, bias=False)
        self.patch_proj = nn.Linear(layout.patch_size * width, width, bias=False)
        self.depatch_expand = nn.Linear(width, layout.patch_size * width, bias=False)
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(layout.padded_vocabulary + 1, width),
            h=nn.ModuleList(Block(settings) for _ in range(settings.n_layer)),
            ln_f=RMSNorm(width),
        ))
        rng_state = torch.Generator(device="cpu").manual_seed(0)
        perm = torch.randperm(layout.feature_dim, generator=rng_state, device="cpu")
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(layout.feature_dim, device="cpu")
        self.register_buffer("feature_perm", perm)
        self.register_buffer("feature_inv_perm", inverse)
        self.rope_cache = None
        self.apply(self._init_weights)
        self.lm_head.weight = nn.Parameter(self.lm_head.weight.detach()[TOKEN_START:TOKEN_START + TOKEN_BINS].clone())
        self.lm_head.out_features = TOKEN_BINS

    def _init_weights(self, module):
        width = self.config.n_embd
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / 5 / width))
        if isinstance(module, SelfAttention):
            nn.init.normal_(module.proj.weight, mean=0.0, std=1 / math.sqrt(width) / self.config.n_layer)

    def _validate(self, ids, metadata):
        layout = self.layout
        if set(metadata) - MODEL_METADATA:
            raise ValueError("Invalid model metadata")
        if ids.ndim != 2 or not len(ids) or len(ids) % layout.group_size or ids.shape[1] != layout.block_size:
            raise ValueError("Invalid input shape")
        base_values = metadata["base_token_ids"]
        available = metadata["base_available"]
        if (base_values.shape != (len(ids), layout.feature_dim) or available.shape != base_values.shape
                or not available.all() or ((base_values < TOKEN_START) | (base_values >= TOKEN_START + TOKEN_BINS)).any()):
            raise ValueError("Missing or invalid base values")
        targets = ids[:, 2].reshape(-1, layout.group_size)
        if (torch.any(ids[:, [0, 1, 3, 4]] != layout.bookend) or torch.any(ids[:, layout.seq_length:] != layout.eos)
                or ((targets != layout.baseline_token) & ((targets < layout.target_start) | (targets >= layout.vocabulary))).any()
                or (targets != targets[:, :1]).any()):
            raise ValueError("Invalid prefix or padding")
        body = ids[:, layout.prefix:layout.seq_length]
        if ((body != layout.mask_token) & ((body < TOKEN_START) | (body >= TOKEN_START + TOKEN_BINS))).any():
            raise ValueError("Invalid target token")
        for key in ("set_id", "source_group_id"):
            groups = metadata[key].reshape(-1, layout.group_size)
            if len(groups) != len(targets) or (groups != groups[:, :1]).any():
                raise ValueError("Inconsistent group IDs")
        mask = metadata.get("mask_indices")
        if mask is not None and (mask.shape != ids.shape or mask.dtype != torch.bool or
                                 mask[:, :layout.prefix].any() or mask[:, layout.seq_length:].any()):
            raise ValueError("Invalid mask_indices")

    def _embed_patches(self, ids, metadata):
        layout = self.layout
        samples, width = len(ids), self.config.n_embd
        padded_features = self.num_patches * layout.patch_size
        body = ids[:, layout.prefix:layout.seq_length].index_select(1, self.feature_perm)
        ordered = torch.cat((ids[:, :layout.prefix], body, ids[:, layout.seq_length:]), dim=1)
        prefix, target_data, tail = self.transformer.wte(ordered).split(
            (layout.prefix, padded_features, ids.shape[1] - layout.prefix - padded_features), dim=1
        )
        target_data = target_data.reshape(samples, self.num_patches, layout.patch_size * width)
        base_values = metadata["base_token_ids"].long().index_select(1, self.feature_perm)
        if self.feature_pad:
            base_values = torch.cat((base_values, ids[:, layout.seq_length:layout.seq_length+self.feature_pad]), dim=1)
        base_values = self.transformer.wte(base_values).reshape_as(target_data)
        half = width // 2
        patches = torch.cat((F.linear(base_values, self.patch_proj.weight[:half]),
                             F.linear(target_data, self.patch_proj.weight[half:])), dim=-1)
        return torch.cat((prefix, patches, tail), dim=1)

    def forward(self, inputs):
        ids, metadata = inputs.noisy_token_ids, inputs.metadata
        self._validate(ids, metadata)
        layout, config = self.layout, self.config
        samples, width = len(ids), config.n_embd
        padded_features = self.num_patches * layout.patch_size
        x = self._embed_patches(ids, metadata)
        x = torch.cat((x[:, :1], torch.zeros_like(x[:, 1:2]), x[:, 2:]), dim=1)
        if self.rope_cache is None or self.rope_cache[0].device != x.device:
            self.rope_cache = rotary_cache(x.shape[1], width // config.n_head, x.device)
        group_size, length = layout.group_size, x.shape[1]
        for axis, block in zip(config.attention_axes, self.transformer.h):
            if axis == "L":
                x = block(x, self.rope_cache)
            else:
                by_sample = x.reshape(-1, group_size, length, width).transpose(1, 2).reshape(-1, group_size, width)
                by_sample = block(by_sample)
                x = by_sample.reshape(-1, length, group_size, width).transpose(1, 2).reshape(samples, length, width)
        x = self.transformer.ln_f(x)
        expanded = self.depatch_expand(x[:, layout.prefix:layout.prefix+self.num_patches]).reshape(samples, padded_features, width)
        mask = metadata.get("mask_indices")
        if mask is None:
            hidden = torch.cat((x[:, :layout.prefix], expanded[:, :layout.feature_dim].index_select(1, self.feature_inv_perm),
                                expanded[:, layout.feature_dim:], x[:, layout.prefix+self.num_patches:]), dim=1)
        else:
            sample, position = mask.nonzero(as_tuple=True)
            hidden = expanded[sample, self.feature_inv_perm[position - layout.prefix]]
        del expanded
        return ModelOutput(self.lm_head(hidden), {
            "is_logits_masked_only": mask is not None, "output_token_support": "bin_only",
            "logit_token_start": TOKEN_START, "logit_bins": TOKEN_BINS,
            "layout_sha256": layout.sha256,
        })


def build_model(settings):
    return TokenModel(Settings(**settings))
