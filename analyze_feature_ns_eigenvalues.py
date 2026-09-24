"""Offline eigenvalue analysis for Standard and Feature-axis NS ViT outputs.

The script does not alter training code or weights.  It captures the tensor
immediately before the attention output projection.  For the Feature-only
model, the raw pre-NS tensor is reconstructed from the *actual* attention
weights and V tensor produced by the same forward pass, while the post-NS
tensor is captured directly at ``to_out``'s input.
"""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import torch
from einops import rearrange

from spectral_protocol import (
    build_test_loader,
    dataset_spec,
    fixed_test_batches,
    model_args,
    strict_load,
)
from models.create_model import create_model


SEEDS = (0, 1, 3)
CONDITIONS = ("standard", "ns_pre", "ns_post")
CHECKPOINTS = {'CIFAR10': {0: {'standard': 'checkpoints/vit_cifar10_standard_seed0/final_weights.pth', 'feature': 'checkpoints/vit_cifar10_ns_seed0/final_weights.pth'}, 1: {'standard': 'checkpoints/vit_cifar10_standard_seed1/final_weights.pth', 'feature': 'checkpoints/vit_cifar10_ns_seed1/final_weights.pth'}, 3: {'standard': 'checkpoints/vit_cifar10_standard_seed3/final_weights.pth', 'feature': 'checkpoints/vit_cifar10_ns_seed3/final_weights.pth'}}, 'CIFAR100': {0: {'standard': 'checkpoints/vit_cifar100_standard_seed0/final_weights.pth', 'feature': 'checkpoints/vit_cifar100_ns_seed0/final_weights.pth'}, 1: {'standard': 'checkpoints/vit_cifar100_standard_seed1/final_weights.pth', 'feature': 'checkpoints/vit_cifar100_ns_seed1/final_weights.pth'}, 3: {'standard': 'checkpoints/vit_cifar100_standard_seed3/final_weights.pth', 'feature': 'checkpoints/vit_cifar100_ns_seed3/final_weights.pth'}}}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", nargs="+", default=["CIFAR10", "CIFAR100"],
        choices=tuple(CHECKPOINTS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-batches", type=int, default=5)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--threshold", type=float, default=1e-6)
    parser.add_argument("--data-path", default="./dataset")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/spectra/vit"),
    )
    return parser.parse_args()


def load_final_weights(path, model):
    path = Path(path)
    if path.name != "final_weights.pth":
        raise ValueError(f"final checkpoint required, got {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise TypeError(f"expected a state dict in {path}")
    strict_load(model, state)
    return path


def build_model(dataset, model_name, checkpoint, heads, device):
    model = create_model(
        32, dataset_spec(dataset).classes, model_args(model_name, heads)
    )
    load_final_weights(checkpoint, model)
    return model.to(device).eval()


class AttentionCapture:
    """Capture real attention intermediates without changing model forward."""

    def __init__(self, model, heads, capture_pre):
        self.heads = heads
        self.capture_pre = capture_pre
        self.qkv = {}
        self.attn = {}
        self.project_input = {}
        self.handles = []
        for block, layer in enumerate(model.transformer.layers, start=1):
            attention = layer[0].fn
            if capture_pre:
                self.handles.append(
                    attention.to_qkv.register_forward_hook(
                        self._save_output(self.qkv, block)
                    )
                )
                self.handles.append(
                    attention.attend.register_forward_hook(
                        self._save_output(self.attn, block)
                    )
                )
            self.handles.append(
                attention.to_out.register_forward_pre_hook(
                    self._save_input(self.project_input, block)
                )
            )

    @staticmethod
    def _save_output(store, block):
        def hook(_module, _inputs, output):
            store[block] = output.detach()
        return hook

    @staticmethod
    def _save_input(store, block):
        def hook(_module, inputs):
            store[block] = inputs[0].detach()
        return hook

    def canonical_project_input(self, block):
        merged = self.project_input[block]
        b, n, inner = merged.shape
        if inner % self.heads:
            raise RuntimeError(f"inner dimension {inner} not divisible by heads")
        return rearrange(merged, "b n (h d) -> b h n d", h=self.heads)

    def raw_attention_output(self, block):
        if not self.capture_pre:
            return self.canonical_project_input(block)
        qkv = self.qkv[block]
        value = qkv.chunk(3, dim=-1)[2]
        value = rearrange(value, "b n (h d) -> b h n d", h=self.heads)
        return torch.matmul(self.attn[block], value)

    def clear(self):
        self.qkv.clear()
        self.attn.clear()
        self.project_input.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


def feature_ns_reference(raw):
    """Exact forward polynomial used by NSAttention."""
    a, b, c = 3.4445, -4.7750, 2.0315
    matrix = raw.transpose(-2, -1)
    original_norm = matrix.norm(dim=(-2, -1), keepdim=True)
    matrix = matrix / original_norm.clamp_min(1e-6)
    gram = matrix @ matrix.mT
    transform = b * gram + c * gram @ gram
    matrix = a * matrix + transform @ matrix
    matrix = (
        matrix
        / matrix.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        * original_norm
    )
    return matrix.transpose(-2, -1)


def spectrum_metrics(canonical, relative_threshold):
    """Return descending raw/normalised spectra and per-matrix metrics."""
    matrix = canonical.transpose(-2, -1).double()
    gram = matrix @ matrix.mT
    eigenvalues = torch.linalg.eigvalsh(gram).flip(-1).clamp_min(0.0)
    trace = eigenvalues.sum(-1, keepdim=True)
    if torch.any(trace <= 0):
        raise RuntimeError("encountered a zero-energy feature matrix")
    normalized = eigenvalues / trace
    largest = eigenvalues[..., 0]
    threshold = largest.unsqueeze(-1) * relative_threshold
    non_negligible = eigenvalues > threshold
    smallest_non_negligible = torch.where(
        non_negligible, eigenvalues, torch.full_like(eigenvalues, float("inf"))
    ).amin(-1)
    condition = largest / smallest_non_negligible
    entropy = -(normalized.clamp_min(torch.finfo(normalized.dtype).tiny).log()
                * normalized).sum(-1)
    metrics = {
        "raw_largest": largest,
        "raw_smallest_non_negligible": smallest_non_negligible,
        "raw_range": largest - eigenvalues[..., -1],
        "normalized_largest": normalized[..., 0],
        "normalized_smallest_non_negligible": (
            smallest_non_negligible / trace.squeeze(-1)
        ),
        "normalized_range": normalized[..., 0] - normalized[..., -1],
        "normalized_std": normalized.std(-1, unbiased=False),
        "thresholded_condition": condition,
        "entropy": entropy,
        "effective_rank": entropy.exp(),
        "stable_rank": trace.squeeze(-1) / largest,
        "raw_trace": trace.squeeze(-1),
    }
    return eigenvalues, normalized, metrics


def mean_and_sd(values):
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else math.nan


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_per_block(records, dim_head):
    rows = []
    for key in sorted(records):
        dataset, seed, condition, block = key
        item = records[key]
        row = {
            "dataset": dataset,
            "seed": seed,
            "condition": condition,
            "block": block,
            "num_matrices": item["raw"].shape[0],
        }
        for name, values in item["metrics"].items():
            row[f"{name}_mean"] = float(values.mean())
            row[f"{name}_sample_sd"] = float(values.std(ddof=1))
        raw_mean = item["raw"].mean(0)
        normalized_mean = item["normalized"].mean(0)
        for index in range(dim_head):
            row[f"raw_eigenvalue_{index + 1}"] = float(raw_mean[index])
            row[f"normalized_eigenvalue_{index + 1}"] = float(
                normalized_mean[index]
            )
        rows.append(row)
    return rows


def aggregate_rows(per_block_rows, group_fields, dim_head):
    grouped = defaultdict(list)
    for row in per_block_rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)
    output = []
    excluded = set(group_fields) | {"seed", "block", "num_matrices", "condition", "dataset"}
    numeric_means = [
        key for key in per_block_rows[0]
        if key not in excluded and key.endswith("_mean")
    ]
    spectra = [
        f"raw_eigenvalue_{i}" for i in range(1, dim_head + 1)
    ] + [
        f"normalized_eigenvalue_{i}" for i in range(1, dim_head + 1)
    ]
    for key, rows in sorted(grouped.items()):
        result = dict(zip(group_fields, key))
        result["num_groups"] = len(rows)
        for field in numeric_means + spectra:
            values = [float(row[field]) for row in rows]
            mean, sd = mean_and_sd(values)
            result[field] = mean
            result[f"{field}_sample_sd"] = sd
        output.append(result)
    return output


def plot_results(across_seed_block, all_block, output_dir, dim_head):
    labels = {
        "standard": "Standard",
        "ns_pre": "NS-trained Pre-NS",
        "ns_post": "NS-trained Post-NS",
    }
    colors = {"standard": "#333333", "ns_pre": "#d95f02", "ns_post": "#1b9e77"}
    for dataset in sorted({row["dataset"] for row in all_block}):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for condition in CONDITIONS:
            row = next(
                row for row in all_block
                if row["dataset"] == dataset and row["condition"] == condition
            )
            spectrum = [row[f"normalized_eigenvalue_{i}"] for i in range(1, dim_head + 1)]
            ax.plot(range(1, dim_head + 1), spectrum, marker="o", markersize=3,
                    label=labels[condition], color=colors[condition])
        ax.set_xlabel("Eigenvalue index (descending)")
        ax.set_ylabel("Normalized eigenvalue")
        ax.set_title(f"{dataset}: Feature-view eigenvalue spectrum")
        ax.set_xticks(range(1, dim_head + 1))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{dataset.lower()}_normalized_spectrum.png", dpi=200)
        fig.savefig(output_dir / f"{dataset.lower()}_normalized_spectrum.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for condition in CONDITIONS:
            rows = sorted(
                (row for row in across_seed_block
                 if row["dataset"] == dataset and row["condition"] == condition),
                key=lambda row: int(row["block"]),
            )
            ax.plot([int(row["block"]) for row in rows],
                    [row["normalized_std_mean"] for row in rows],
                    marker="o", label=labels[condition], color=colors[condition])
        ax.set_xlabel("Transformer block")
        ax.set_ylabel("SD of normalized eigenvalues")
        ax.set_title(f"{dataset}: spectrum spread by block")
        ax.set_xticks(range(1, 10))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{dataset.lower()}_spread_by_block.png", dpi=200)
        fig.savefig(output_dir / f"{dataset.lower()}_spread_by_block.pdf")
        plt.close(fig)


def comparison_rows(across_seed_block, dim_head):
    by_key = {
        (row["dataset"], int(row["block"]), row["condition"]): row
        for row in across_seed_block
    }
    output = []
    datasets = sorted({row["dataset"] for row in across_seed_block})
    for dataset in datasets:
        for block in range(1, 10):
            standard = by_key[(dataset, block, "standard")]
            pre = by_key[(dataset, block, "ns_pre")]
            post = by_key[(dataset, block, "ns_post")]
            standard_p = np.array([
                standard[f"normalized_eigenvalue_{i}"] for i in range(1, dim_head + 1)
            ])
            pre_p = np.array([
                pre[f"normalized_eigenvalue_{i}"] for i in range(1, dim_head + 1)
            ])
            post_p = np.array([
                post[f"normalized_eigenvalue_{i}"] for i in range(1, dim_head + 1)
            ])
            output.append({
                "dataset": dataset,
                "block": block,
                "pre_normalized_std": pre["normalized_std_mean"],
                "post_normalized_std": post["normalized_std_mean"],
                "post_minus_pre_normalized_std": (
                    post["normalized_std_mean"] - pre["normalized_std_mean"]
                ),
                "pre_normalized_range": pre["normalized_range_mean"],
                "post_normalized_range": post["normalized_range_mean"],
                "post_minus_pre_normalized_range": (
                    post["normalized_range_mean"] - pre["normalized_range_mean"]
                ),
                "standard_vs_pre_spectrum_rmse": float(np.sqrt(np.mean((standard_p - pre_p) ** 2))),
                "standard_vs_post_spectrum_rmse": float(np.sqrt(np.mean((standard_p - post_p) ** 2))),
                "post_closer_to_standard": float(np.sqrt(np.mean((standard_p - post_p) ** 2)))
                < float(np.sqrt(np.mean((standard_p - pre_p) ** 2))),
            })
    return output


def main():
    args = parse_args()
    invalid_seeds = sorted(set(args.seeds) - set(SEEDS))
    if invalid_seeds:
        raise ValueError(f"unsupported seeds: {invalid_seeds}")
    if args.threshold <= 0:
        raise ValueError("threshold must be positive")
    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    records = {}
    reconstruction_checks = []
    checkpoint_records = []
    dim_head = 192 // args.heads

    for dataset in args.datasets:
        loader = build_test_loader(
            dataset, args.data_path, args.batch_size
        )
        for seed in args.seeds:
            paths = CHECKPOINTS[dataset][seed]
            standard = build_model(
                dataset, "vit", paths["standard"], args.heads, device
            )
            feature = build_model(
                dataset, "vit_ns",
                paths["feature"], args.heads, device,
            )
            if len(standard.transformer.layers) != 9 or len(feature.transformer.layers) != 9:
                raise RuntimeError("expected exactly 9 Transformer blocks")
            standard_capture = AttentionCapture(standard, args.heads, capture_pre=False)
            feature_capture = AttentionCapture(feature, args.heads, capture_pre=True)
            arrays = {condition: [[] for _ in range(9)] for condition in CONDITIONS}
            checkpoint_records.append({
                "dataset": dataset, "seed": seed,
                "standard": paths["standard"], "feature": paths["feature"],
            })

            with torch.inference_mode():
                for batch_index, sample_start, sample_end, images, _targets in fixed_test_batches(
                    loader, args.num_batches
                ):
                    images = images.to(device)
                    standard_capture.clear()
                    feature_capture.clear()
                    standard(images)
                    feature(images)
                    for block in range(1, 10):
                        standard_raw = standard_capture.raw_attention_output(block)
                        feature_pre = feature_capture.raw_attention_output(block)
                        feature_post = feature_capture.canonical_project_input(block)
                        reconstructed = feature_ns_reference(feature_pre)
                        maximum_error = float((reconstructed - feature_post).abs().max())
                        reconstruction_checks.append({
                            "dataset": dataset, "seed": seed,
                            "batch_index": batch_index, "block": block,
                            "max_abs_error": maximum_error,
                            "within_tolerance": maximum_error <= 2e-6,
                        })
                        if maximum_error > 2e-6:
                            raise RuntimeError(
                                f"post-NS reconstruction mismatch: {dataset} seed={seed} "
                                f"batch={batch_index} block={block} error={maximum_error}"
                            )
                        tensors = {
                            "standard": standard_raw,
                            "ns_pre": feature_pre,
                            "ns_post": feature_post,
                        }
                        for condition, tensor in tensors.items():
                            raw, normalized, metrics = spectrum_metrics(
                                tensor, args.threshold
                            )
                            arrays[condition][block - 1].append({
                                "raw": raw.cpu().numpy(),
                                "normalized": normalized.cpu().numpy(),
                                "metrics": {
                                    key: value.cpu().numpy()
                                    for key, value in metrics.items()
                                },
                            })
                    print(
                        f"{dataset} seed={seed} batch={batch_index} "
                        f"samples={sample_start}-{sample_end}"
                    )

            for condition in CONDITIONS:
                for block in range(1, 10):
                    parts = arrays[condition][block - 1]
                    raw = np.concatenate([part["raw"].reshape(-1, dim_head) for part in parts])
                    normalized = np.concatenate([
                        part["normalized"].reshape(-1, dim_head) for part in parts
                    ])
                    metrics = {
                        key: np.concatenate([
                            part["metrics"][key].reshape(-1) for part in parts
                        ])
                        for key in parts[0]["metrics"]
                    }
                    records[(dataset, seed, condition, block)] = {
                        "raw": raw, "normalized": normalized, "metrics": metrics,
                    }

            npz_payload = {}
            for condition_index, condition in enumerate(CONDITIONS):
                npz_payload[f"{condition}_raw"] = np.stack([
                    records[(dataset, seed, condition, block)]["raw"]
                    for block in range(1, 10)
                ])
                npz_payload[f"{condition}_normalized"] = np.stack([
                    records[(dataset, seed, condition, block)]["normalized"]
                    for block in range(1, 10)
                ])
            np.savez_compressed(
                raw_dir / f"{dataset.lower()}_seed{seed}_spectra.npz",
                **npz_payload,
            )
            standard_capture.close()
            feature_capture.close()
            del standard, feature

    per_block = summarize_per_block(records, dim_head)
    across_seed_block = aggregate_rows(
        per_block, ("dataset", "condition", "block"), dim_head
    )
    all_block = aggregate_rows(
        per_block, ("dataset", "condition"), dim_head
    )
    comparisons = comparison_rows(across_seed_block, dim_head)
    write_csv(args.output_dir / "per_seed_block.csv", per_block)
    write_csv(args.output_dir / "across_seed_block.csv", across_seed_block)
    write_csv(args.output_dir / "all_block.csv", all_block)
    write_csv(args.output_dir / "block_comparisons.csv", comparisons)
    write_csv(args.output_dir / "reconstruction_checks.csv", reconstruction_checks)
    plot_results(across_seed_block, all_block, args.output_dir, dim_head)

    metadata = {
        "protocol": "feature_axis_eigenvalue_analysis_v1",
        "device": str(device),
        "datasets": args.datasets,
        "seeds": args.seeds,
        "batch_size": args.batch_size,
        "num_batches": args.num_batches,
        "fixed_test_samples": f"0-{args.batch_size * args.num_batches - 1}",
        "blocks": 9,
        "heads": args.heads,
        "tokens": 65,
        "dim_head": dim_head,
        "feature_matrix_shape": [dim_head, 65],
        "gram_shape": [dim_head, dim_head],
        "relative_eigenvalue_threshold": args.threshold,
        "checkpoints": checkpoint_records,
        "hooks": {
            "standard": "input of Attention.to_out (raw heads after attn @ V and head merge)",
            "ns_pre": "reconstructed attn @ V from actual attend and to_qkv outputs",
            "ns_post": "input of NSAttention.to_out after NS and head merge",
        },
        "all_reconstruction_checks_passed": all(
            row["within_tolerance"] for row in reconstruction_checks
        ),
        "maximum_reconstruction_error": max(
            row["max_abs_error"] for row in reconstruction_checks
        ),
    }
    with (args.output_dir / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Wrote analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
