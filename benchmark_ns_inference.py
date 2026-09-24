"""Controlled CUDA inference benchmark for Standard vs Feature-axis NS attention.

The benchmark uses a fixed CIFAR-100-shaped tensor already resident on the GPU.
It excludes data loading, host-to-device transfer, loss computation, and backward.
"""

import argparse
import csv
import json
import platform
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.create_model import create_model


ARCHITECTURES = {'vit': {'standard': 'vit', 'ns': 'vit_ns', 'checkpoint': 'checkpoints/vit_cifar100_ns_seed0/checkpoint.pth'}, 'swin': {'standard': 'swin', 'ns': 'swin_ns', 'checkpoint': 'checkpoints/swin_cifar100_ns_seed0/checkpoint.pth'}}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference-only CUDA benchmark for Feature-axis NS attention"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="optional batch-size sweep; overrides --batch-size",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--data-path", default="./dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/inference/formal_results.json"),
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path("outputs/inference/formal_results.csv"),
    )
    return parser.parse_args()


def model_args(model_name, heads):
    return SimpleNamespace(
        model=model_name,
        sd=0.1,
        is_SPT=False,
        is_LSA=False,
        heads=heads,
    )


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or "model_state_dict" not in saved:
        raise TypeError(f"checkpoint has no model_state_dict: {path}")
    if saved.get("epoch") != 99:
        raise ValueError(
            f"expected final epoch=99 checkpoint, got {saved.get('epoch')}: {path}"
        )
    return saved["model_state_dict"], {
        "path": path,
        "epoch": int(saved["epoch"]),
        "best_acc1": float(saved["best_acc1"]),
    }


def build_pair(architecture, heads):
    names = ARCHITECTURES[architecture]
    common_state, checkpoint = load_checkpoint(names["checkpoint"])

    models = {}
    for config in ("standard", "ns"):
        model_name = names[config]
        model = create_model(32, 100, model_args(model_name, heads))
        model.load_state_dict(common_state, strict=True)
        model = model.eval()
        models[config] = model

    standard_state = models["standard"].state_dict()
    ns_state = models["ns"].state_dict()
    if tuple(standard_state) != tuple(ns_state):
        raise RuntimeError(f"{architecture}: state-dict keys differ")
    unequal = [
        key for key in standard_state
        if not torch.equal(standard_state[key], ns_state[key])
    ]
    if unequal:
        raise RuntimeError(
            f"{architecture}: parameter/buffer values differ: {unequal[:5]}"
        )
    return models, checkpoint


def load_fixed_cifar100_batch(data_path, batch_size, device):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5070, 0.4865, 0.4409),
            (0.2673, 0.2564, 0.2762),
        ),
    ])
    dataset = datasets.CIFAR100(
        data_path,
        train=False,
        download=False,
        transform=transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    images, _targets = next(iter(loader))
    if images.shape[0] != batch_size:
        raise RuntimeError("CIFAR-100 test set did not supply a full batch")
    return images.to(device=device, dtype=torch.float32)


def forward_only(model, images):
    with torch.inference_mode():
        return model(images)


def validate_output(model, images):
    output = forward_only(model, images)
    torch.cuda.synchronize(images.device)
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError("non-finite inference output")


def measure_round(model, images, warmup, iterations):
    for _ in range(warmup):
        forward_only(model, images)
    torch.cuda.synchronize(images.device)

    samples_ms = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(images.device)
        start.record()
        forward_only(model, images)
        end.record()
        end.synchronize()
        samples_ms.append(float(start.elapsed_time(end)))
    torch.cuda.synchronize(images.device)
    return samples_ms


def summarize_samples(
    round_samples,
    batch_size,
    round_peak_allocated_bytes,
    round_peak_reserved_bytes,
    total_memory_bytes,
):
    all_samples = [sample for samples in round_samples for sample in samples]
    round_means = [statistics.fmean(samples) for samples in round_samples]
    mean_ms = statistics.fmean(all_samples)
    return {
        "mean_latency_ms": mean_ms,
        "iteration_sample_sd_ms": statistics.stdev(all_samples),
        "round_mean_sd_ms": statistics.stdev(round_means),
        "throughput_images_per_second": batch_size * 1000.0 / mean_ms,
        "peak_memory_allocated_mb": (
            max(round_peak_allocated_bytes) / (1024.0 ** 2)
        ),
        "peak_memory_reserved_mb": (
            max(round_peak_reserved_bytes) / (1024.0 ** 2)
        ),
        "peak_reserved_fraction_of_gpu": (
            max(round_peak_reserved_bytes) / total_memory_bytes
        ),
        "round_peak_allocated_mb": [
            value / (1024.0 ** 2)
            for value in round_peak_allocated_bytes
        ],
        "round_peak_reserved_mb": [
            value / (1024.0 ** 2)
            for value in round_peak_reserved_bytes
        ],
        "round_means_ms": round_means,
        "samples_ms": round_samples,
    }


def benchmark_architecture(
    architecture, images, heads, device, warmup, iterations, rounds
):
    models, checkpoint = build_pair(architecture, heads)
    measurements = {"standard": [], "ns": []}
    peak_allocated = {"standard": [], "ns": []}
    peak_reserved = {"standard": [], "ns": []}
    round_orders = []
    total_memory = torch.cuda.get_device_properties(device).total_memory

    for round_index in range(rounds):
        order = (
            ["standard", "ns"]
            if round_index % 2 == 0
            else ["ns", "standard"]
        )
        round_orders.append(order)
        print(
            f"{architecture}: round {round_index + 1}/{rounds}, "
            f"order={' -> '.join(order)}",
            flush=True,
        )
        for config in order:
            torch.cuda.empty_cache()
            model = models[config].to(device).eval()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            validate_output(model, images)
            print(
                f"  {config}: warmup={warmup}, measured={iterations}",
                flush=True,
            )
            samples = measure_round(
                model, images, warmup, iterations
            )
            measurements[config].append(samples)
            peak_allocated[config].append(
                torch.cuda.max_memory_allocated(device)
            )
            peak_reserved[config].append(
                torch.cuda.max_memory_reserved(device)
            )
            model.to("cpu")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    summaries = {
        config: summarize_samples(
            samples,
            images.shape[0],
            peak_allocated[config],
            peak_reserved[config],
            total_memory,
        )
        for config, samples in measurements.items()
    }
    standard_ms = summaries["standard"]["mean_latency_ms"]
    ns_ms = summaries["ns"]["mean_latency_ms"]
    relative_overhead_percent = (ns_ms / standard_ms - 1.0) * 100.0

    del models
    torch.cuda.empty_cache()
    return {
        "architecture": architecture,
        "batch_size": int(images.shape[0]),
        "models": {
            "standard": ARCHITECTURES[architecture]["standard"],
            "ns": ARCHITECTURES[architecture]["ns"],
        },
        "shared_checkpoint": checkpoint,
        "same_initial_state_dict": True,
        "round_orders": round_orders,
        "configurations": summaries,
        "relative_overhead_percent": relative_overhead_percent,
        "latency_ratio_ns_over_standard": ns_ms / standard_ms,
    }


def make_csv_rows(results):
    rows = []
    for result in results:
        for config, metrics in result["configurations"].items():
            rows.append({
                "architecture": result["architecture"],
                "batch_size": result["batch_size"],
                "config": config,
                "model": result["models"][config],
                "mean_latency_ms": metrics["mean_latency_ms"],
                "iteration_sample_sd_ms": metrics[
                    "iteration_sample_sd_ms"
                ],
                "round_mean_sd_ms": metrics["round_mean_sd_ms"],
                "throughput_images_per_second": metrics[
                    "throughput_images_per_second"
                ],
                "peak_memory_allocated_mb": metrics[
                    "peak_memory_allocated_mb"
                ],
                "peak_memory_reserved_mb": metrics[
                    "peak_memory_reserved_mb"
                ],
                "peak_reserved_fraction_of_gpu": metrics[
                    "peak_reserved_fraction_of_gpu"
                ],
                "relative_overhead_percent": (
                    0.0
                    if config == "standard"
                    else result["relative_overhead_percent"]
                ),
                "latency_ratio_vs_standard": (
                    1.0
                    if config == "standard"
                    else result["latency_ratio_ns_over_standard"]
                ),
            })
    return rows


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    batch_sizes = args.batch_sizes or [args.batch_size]
    if any(batch_size <= 0 for batch_size in batch_sizes):
        raise ValueError("batch sizes must be positive")
    if len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("batch sizes must not contain duplicates")
    if args.warmup != 50 or args.iterations != 200 or args.rounds < 3:
        raise ValueError(
            "formal protocol requires warmup=50, iterations=200, rounds>=3"
        )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    results = []
    for batch_size in batch_sizes:
        images = load_fixed_cifar100_batch(
            args.data_path, batch_size, device
        )
        for architecture in ARCHITECTURES:
            results.append(benchmark_architecture(
                architecture,
                images,
                args.heads,
                device,
                args.warmup,
                args.iterations,
                args.rounds,
            ))
        del images
        torch.cuda.empty_cache()

    output = {
        "protocol": "controlled_ns_inference_batch_sweep_v2",
        "mode": "inference_only",
        "dataset_shape": "CIFAR100",
        "dataset_split": "test",
        "sample_indices_per_batch": {
            str(batch_size): [0, batch_size - 1]
            for batch_size in batch_sizes
        },
        "normalization_mean": [0.5070, 0.4865, 0.4409],
        "normalization_std": [0.2673, 0.2564, 0.2762],
        "input_shapes": [
            [batch_size, 3, 32, 32] for batch_size in batch_sizes
        ],
        "dtype": "torch.float32",
        "device": torch.cuda.get_device_name(device),
        "gpu_total_memory_mb": (
            torch.cuda.get_device_properties(device).total_memory
            / (1024.0 ** 2)
        ),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "batch_sizes": batch_sizes,
        "warmup_iterations_per_configuration_per_round": args.warmup,
        "measured_iterations_per_configuration_per_round": args.iterations,
        "rounds": args.rounds,
        "total_measured_iterations_per_configuration": (
            args.iterations * args.rounds
        ),
        "input_preloaded_on_gpu": True,
        "model_eval": True,
        "torch_inference_mode": True,
        "backward": False,
        "dataloader_in_timed_region": False,
        "host_to_device_transfer_in_timed_region": False,
        "cuda_events": True,
        "cuda_synchronization": True,
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")

    rows = make_csv_rows(results)
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nInference-only benchmark summary")
    print(
        "architecture,batch_size,config,mean_ms,round_mean_sd_ms,"
        "throughput_images_s,relative_overhead_percent,"
        "peak_allocated_mb,peak_reserved_mb"
    )
    for row in rows:
        print(
            f'{row["architecture"]},{row["batch_size"]},'
            f'{row["config"]},'
            f'{row["mean_latency_ms"]:.6f},'
            f'{row["round_mean_sd_ms"]:.6f},'
            f'{row["throughput_images_per_second"]:.3f},'
            f'{row["relative_overhead_percent"]:.3f},'
            f'{row["peak_memory_allocated_mb"]:.3f},'
            f'{row["peak_memory_reserved_mb"]:.3f}'
        )
    print(f"Wrote {args.output}")
    print(f"Wrote {args.csv_output}")


if __name__ == "__main__":
    main()
