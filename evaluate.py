"""Score predictions against the fixture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from fixture import load_fixture
from bench_core import TOKEN_BINS, TOKEN_START, decode_values, encode_values
from runtime import atomic_output, file_sha256


def delta_metrics(predicted_mean, cond_mean, base_mean, target):
    pred, truth, base_ref = [np.asarray(x, dtype=np.float64) for x in (predicted_mean, cond_mean, base_mean)]
    if (pred.ndim != 1 or truth.shape != pred.shape or base_ref.shape != pred.shape
            or not 0 <= target < len(pred)
            or any(not np.isfinite(x).all() or (x < 0).any() for x in (pred, truth, base_ref))):
        raise ValueError("Invalid target or mean values")
    other_coords = np.arange(len(pred)) != target
    error = np.log1p(pred) - np.log1p(truth)
    delta = np.log1p(truth) - np.log1p(base_ref)
    energy = np.square(delta[other_coords]).sum()
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Invalid normalization denominator")
    return {
        "rel_err": float(np.square(error[other_coords]).sum() / energy),
        "rel_err_full": float(np.square(error).sum() / np.square(delta).sum()),
        "ref_energy": float(energy),
        "log_mean_mse": float(np.square(error[other_coords]).mean()),
        "log_mean_mse_full": float(np.square(error).mean()),
        "raw_mean_mae": float(np.abs(pred[other_coords] - truth[other_coords]).mean()),
        "raw_mean_mae_full": float(np.abs(pred - truth).mean()),
        "indexed_pred_mean": float(pred[target]),
        "indexed_ref_mean": float(truth[target]),
    }


def row_rank_score(predicted, truths, base, targets):
    axis = np.ones(truths.shape[1], dtype=bool)
    axis[targets] = False
    if len(targets) < 2 or not axis.any():
        raise ValueError("Insufficient data for ranking")
    normalized = []
    zero = []
    for means in (predicted, truths):
        delta = np.log1p(means[:, axis]) - np.log1p(base[axis])
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        zero.append(int((norm == 0).sum()))
        normalized.append(np.divide(delta, norm, out=np.zeros_like(delta), where=norm != 0))
    scores = np.einsum("ig,jg->ij", normalized[0], normalized[1])
    correct = scores.diagonal()[:, None]
    ranking = (scores < correct).astype(float) + .5 * (scores == correct)
    np.fill_diagonal(ranking, 0)
    per_target = ranking.sum(axis=1) / (len(targets) - 1)
    return {"mean": float(per_target.mean()), "per_target": per_target.tolist(),
            "zero_pred_rows": zero[0], "zero_ref_rows": zero[1], "feature_dim": int(axis.sum())}


def check_sampled_values(values, targets):
    """Reject constant or duplicate predictions."""
    seen_samples = {}
    for index, target in enumerate(targets):
        block = values[index]
        if block.min() == block.max():
            raise ValueError(f"Target {target} has constant predictions")
        for previous in range(index):
            if np.array_equal(block, values[previous]):
                raise ValueError(f"Target {target} repeats predictions for target {targets[previous]}")
        for sample, row in enumerate(block):
            profile = row.tobytes()
            if profile in seen_samples:
                old_target, old_sample = seen_samples[profile]
                raise ValueError(f"Duplicate prediction rows ({old_target}, {old_sample}) and ({target}, {sample})")
            seen_samples[profile] = (target, sample)


def evaluate(data_path, prediction_path):
    fixture = load_fixture(data_path)
    cond_means = np.asarray(fixture["cond_mean"], dtype=np.float64)
    base = np.asarray(fixture["base_mean"], dtype=np.float64)
    observations = fixture["eval_cond"]
    targets = fixture["cond_ids"]
    with np.load(prediction_path, allow_pickle=False) as prediction:
        values = prediction["values"]
        identifiers = prediction["cond_ids"]
        if identifiers.dtype.kind not in "iu" or not np.array_equal(identifiers, targets):
            raise ValueError("Prediction IDs or order differ from the fixture")
        keys = ("data_sha256", "checkpoint_sha256", "checkpoint_step", "weights", "device", "precision", "steps", "seed")
        binding = {key: prediction[key].item() for key in keys}
    if binding["data_sha256"] != file_sha256(data_path):
        raise ValueError("Predictions were produced with a different fixture")
    if (re.fullmatch(r"[a-f0-9]{64}", str(binding["checkpoint_sha256"])) is None
            or binding["checkpoint_step"] < 1 or binding["steps"] < 1
            or binding["weights"] != "ema-0.05" or binding["precision"] not in ("fp32", "bf16")
            or not binding["device"]):
        raise ValueError("Invalid inference metadata")
    if values.dtype != np.uint32 or values.shape != observations.shape or len(targets) != len(values):
        raise ValueError("Invalid prediction shape or dtype")
    valid_values = decode_values(np.arange(TOKEN_START, TOKEN_START + TOKEN_BINS, dtype=np.int64))
    if not np.isin(values, valid_values).all():
        raise ValueError("Unsupported prediction values")
    check_sampled_values(values, targets)

    means = values.mean(axis=1)
    per_target = []
    for index, target in enumerate(targets.tolist()):
        truth = cond_means[index]
        reference = observations[index]
        item = delta_metrics(means[index], truth, base, target)
        quantized = decode_values(encode_values(reference))
        item.update(target=target,
                    raw_reference_rel_err=delta_metrics(reference.mean(0), truth, base, target)["rel_err"],
                    quantized_reference_rel_err=delta_metrics(quantized.mean(0), truth, base, target)["rel_err"],
                    pred_zero_fraction=float((values[index] == 0).mean()),
                    reference_zero_fraction=float((reference == 0).mean()),
                    pred_cap_fraction=float((values[index] == valid_values[-1]).mean()),
                    marginal_variance_mae=float(np.abs(values[index].var(0) - reference.var(0)).mean()))
        per_target.append(item)
    return {
        "evaluation_device": "cpu", "inference": binding, "shape": list(values.shape),
        "macro_rel_err": float(np.mean([row["rel_err"] for row in per_target])),
        "raw_reference_macro_rel_err": float(np.mean([row["raw_reference_rel_err"] for row in per_target])),
        "quantized_reference_macro_rel_err": float(np.mean([row["quantized_reference_rel_err"] for row in per_target])),
        "row_rank_score": row_rank_score(means, cond_means, base, targets),
        "per_target": per_target,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fixture.npz"))
    parser.add_argument("--predictions", type=Path, default=Path("runs/predictions.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/metrics.json"))
    args = parser.parse_args()
    if args.output.resolve() in {args.data.resolve(), args.predictions.resolve()}:
        parser.error("The output path must differ from both inputs")
    report = evaluate(args.data, args.predictions)
    payload = (json.dumps(report, allow_nan=False, indent=2) + "\n").encode()
    with atomic_output(args.output) as stream:
        stream.write(payload)
    print(json.dumps({"stage": "evaluation", "macro_rel_err": report["macro_rel_err"],
                      "row_rank_score": report["row_rank_score"]["mean"],
                      "shape": report["shape"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
