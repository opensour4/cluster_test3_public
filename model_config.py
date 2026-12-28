"""Shared benchmark settings."""

FEATURE_DIM = 18533
GROUP_SIZE = 128
SUPPORTED_MICRO_GROUPS = (1, 2)
DEFAULT_MICRO_GROUPS = 1
PARAMETERS = 123_543_040


def default_accumulation(micro_groups):
    if micro_groups not in SUPPORTED_MICRO_GROUPS:
        raise ValueError(f"Unsupported micro_groups value {micro_groups}")
    return 16 // micro_groups


def settings():
    return dict(feature_dim=FEATURE_DIM, group_size=GROUP_SIZE, n_layer=13, n_embd=640, n_head=10,
                intermediate_size=2560, attention_axes=["L", "N"] * 6 + ["L"], attn_module="SDPA")


def dense_model_flops_per_update(global_samples, cfg=None):
    """Estimate FLOPs per update."""
    from collections.abc import Mapping
    from operator import index

    samples = index(global_samples)
    if samples < 0:
        raise ValueError("global_samples must be nonnegative")
    config = settings() if cfg is None else (cfg if isinstance(cfg, Mapping) else vars(cfg))
    d, hidden = config["n_embd"], config["intermediate_size"]
    group, feature_dim = config["group_size"], config["feature_dim"]
    slots, bins, prefix = 32, 48, 5
    patches = (feature_dim + slots - 1) // slots
    length = prefix + patches + int(feature_dim % slots == 0)
    axes = config["attention_axes"]
    if len(axes) != config["n_layer"] or set(axes) - {"L", "N"}:
        raise ValueError("Invalid layer configuration")
    projection = 6 * length * (4 * d * d + 3 * d * hidden)
    blocks = sum(projection + 12 * length * d * (length if axis == "L" else group)
                 for axis in axes)
    categories = bins + 2
    tokens = slots * patches
    patch_input = 4 * tokens * categories * d
    bin_output = 6 * tokens * bins * d
    weight_products = 6 * slots * d * d * (categories + bins)
    reference_samples = 2 * group
    return samples * (blocks + patch_input + bin_output + weight_products / reference_samples)
