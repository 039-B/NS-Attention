# NS Attention

**Paper:** [NS-ATTENTION: Newton–Schulz Transformations of Attention Outputs in Vision Transformers](https://arxiv.org/abs/2609.27735)

## Overview

This project studies Muon-inspired Newton–Schulz (NS) transformations applied
**directly to Transformer attention outputs**. NS acts after attention-weighted
value aggregation and before head merging/output projection. The main method
uses the **Feature view**: a feature-by-token matrix within each attention head,
with **K=1** polynomial update. We evaluate ViT and Swin on CIFAR-10 and CIFAR-100,
with an additional single-seed JiT-B experiment on ImageNet-1k.

## Key Findings

- Feature-view NS improves final classification accuracy in **all 12 matched-seed
  comparisons** (four backbone/dataset pairs, seeds 0, 1, 3).
- Mean gains: **+0.38 pp** for ViT/CIFAR-10, **+0.82 pp** for ViT/CIFAR-100,
  **+0.25 pp** for Swin/CIFAR-10, and **+0.83 pp** for Swin/CIFAR-100.
- Spectral analysis shows systematic attention-output changes: aggregate results
  support increased entropy effective rank and reduced leading-eigenvalue
  concentration, with some block-level exceptions.
- Inference overhead is non-trivial. These observations do **not** establish that
  spectral changes cause the accuracy gains.

## Method

For head outputs `X` shaped `[batch, heads, tokens, head_dim]`, transpose the last
axes to form `M` shaped `[batch, heads, head_dim, tokens]`. Swin uses windows in
place of full-image token sequences.

Save `r = ||M||_F` and normalize `Z = M / max(r, 1e-6)`. Each NS update is:

```text
A = Z @ Z.T
Z = 3.4445 * Z + (-4.7750 * A + 2.0315 * A @ A) @ Z
```

For matrices with more rows than columns (Swin), the same update is computed
with the smaller Gram `Z.T @ Z`.

Restore the saved norm with `Z / max(||Z||_F, 1e-6) * r`, then transpose back,
merge heads and apply the output projection. Transposes and norms act on the
last two dimensions. The published configuration is fully differentiated and
uses LayerNorm. **K=1** is the main method. No trainable NS parameters are added.

## Classification Results

Final test accuracy (%), mean ± sample SD over seeds 0, 1, 3:

| Backbone | Dataset | Standard Attention | NS Attention | Gain |
|---|---|---:|---:|---:|
| ViT | CIFAR-10 | 93.50 ± 0.11 | 93.88 ± 0.20 | +0.38 pp |
| ViT | CIFAR-100 | 72.43 ± 0.21 | 73.25 ± 0.49 | +0.82 pp |
| Swin | CIFAR-10 | 95.10 ± 0.10 | 95.35 ± 0.06 | +0.25 pp |
| Swin | CIFAR-100 | 77.37 ± 0.11 | 78.19 ± 0.30 | +0.83 pp |

[Per-seed evidence](results/accuracy/per_seed.csv) and
[protocol/provenance](docs/PROTOCOL.md) are retained. All results use LayerNorm;
Best accuracy is not substituted for Final.

## Iteration Ablation

| ViT dataset | NS K=1 | NS K=2 |
|---|---:|---:|
| CIFAR-10 | 93.88 ± 0.20 | 93.49 ± 0.08 |
| CIFAR-100 | 73.25 ± 0.49 | 73.05 ± 0.73 |

K=2 uses two consecutive polynomial updates between one initial normalization
and one final norm restoration. It was formally tested **only for ViT**; there
are **no formal Swin K=2 runs**. The mean accuracy did not improve over K=1.

## Representation Analysis

We measure the eigenvalues of the feature Gram matrix `G = M @ M.T` to describe
how attention-output energy is distributed across feature directions. Each
matrix's eigenvalues are normalized to sum to one before computing the leading
eigenvalue, eigenvalue-entropy effective rank, and spectrum SD, then averaging.
This measures spectral concentration rather than just representation scale.

On both datasets, aggregate Standard-versus-Post-NS comparisons for ViT and Swin
show lower leading-eigenvalue concentration, higher entropy effective rank and
lower spectrum SD. Swin's three metrics agree in direction for all six
dataset-seed combinations and all 18 seed-stage combinations, but not every
seed-block. ViT additionally includes pre-/post-NS spectra. These are descriptive
comparisons of trained models, not evidence of a causal accuracy mechanism.
See [spectral results](results/spectra/) and [metric definitions](docs/PROTOCOL.md).

## Computational Cost

Batch-128 FP32 inference on one **RTX 4060 Laptop GPU**:

| Backbone | Standard | NS Attention | Latency increase |
|---|---:|---:|---:|
| ViT | 28.64 ms/batch | 40.41 ms/batch | ≈41% |
| Swin | 29.16 ms/batch | 41.61 ms/batch | ≈43% |

**Swin implementation update.** Swin head matrices are 32×16, so NS now uses the
16×16 Gram `Z.T @ Z` instead of the equivalent 32×32 `Z @ Z.T`. The original
32×32 implementation had ≈104% overhead (23.81 → 48.51 ms/batch, measured in an
earlier session). On the three CIFAR-100 Swin NS checkpoints both forms give the
same accuracy and identical predictions
([check](verification/swin_small_gram_equivalence.csv)); CIFAR-10 checkpoints were
not re-evaluated. Set `NSWindowAttention.ns_small_gram = False` for the original.

Batch-128 FP32 on one **RTX PRO 5000**, including a full training step (forward,
loss, backward, AdamW):

| Backbone | Mode | Standard | NS Attention | Increase |
|---|---|---:|---:|---:|
| ViT | Inference | 4.09 ms | 5.56 ms | ≈36% |
| ViT | Training step | 13.25 ms | 18.00 ms | ≈36% |
| Swin | Inference | 5.38 ms | 6.95 ms | ≈29% |
| Swin | Training step | 18.39 ms | 25.01 ms | ≈36% |

All use PyTorch 2.8.0, 32×32 inputs already on the GPU and no `torch.compile`;
Standard/NS share the same weights to isolate operator cost. Data loading is
excluded. [Raw timing results](results/inference/); see [protocol](docs/PROTOCOL.md).

## ImageNet-1k

Inserting NS into a ViT-B-scale JiT-B model gives 74.17% top-1 versus 73.25% for
Standard at epoch 100 (+0.92 pp, **single seed**, intermediate checkpoint), with
+25.7% inference and +23.6% training-step time. Model, training
script, settings and logs are in [imagenet/](imagenet/README.md).

## Reproduction

Known environment: Python 3.9, PyTorch 2.8.0, torchvision 0.23.0. Install the
appropriate PyTorch build for your CUDA platform, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/summarize_accuracy.py
```

Training requires a CUDA GPU. These commands run the seeds sequentially:

```bash
python scripts/run_training.py --backbone vit --dataset CIFAR100 --configuration standard --seeds 0 1 3
python scripts/run_training.py --backbone vit --dataset CIFAR100 --configuration ns --seeds 0 1 3
python scripts/run_training.py --backbone vit --dataset CIFAR100 --configuration ns_k2 --seeds 0 1 3
```

Use `--backbone swin` for Standard/NS Swin, or `--dataset CIFAR10`. Add `--dry-run`
to inspect commands without training. Existing runs are not overwritten.
CIFAR data downloads to `dataset/`; checkpoint paths are listed in
[formal_runs.json](configs/formal_runs.json).

Public model IDs are `vit`, `vit_ns`, `vit_ns_k2`, `swin`, and `swin_ns`.
Example evaluation with a matching checkpoint you supply:

```bash
python evaluate.py --model vit_ns --dataset CIFAR100 --checkpoint checkpoints/vit_cifar100_ns_seed0/final_weights.pth
```

Spectral analysis and inference benchmarks require datasets and checkpoints at
the documented paths:

```bash
python analyze_feature_ns_eigenvalues.py --cpu
python analyze_swin_feature_eigenvalues.py
python benchmark_ns_inference.py --batch-size 128 --warmup 50 --iterations 200 --rounds 3
```

Inference and training-step speed with random weights needs only a CUDA GPU:

```bash
python benchmark_cifar_speed.py --out outputs/inference/cifar_speed.json
```

Pretrained checkpoints are **not included in this release** and may be provided
separately later. No download links are currently available. See
[checkpoint conventions](docs/CHECKPOINTS.md). New outputs go to `outputs/`;
retained paper results remain under `results/`.

## Repository Structure

- `models/`, `utils/`, `main.py`, `evaluate.py`: model and training implementation.
- `configs/`, `scripts/`: formal run inventory and reproducibility commands.
- `analyze_*eigenvalues.py`, `spectral_protocol.py`: spectral analysis.
- `benchmark_ns_inference.py`: controlled forward-only timing.
- `benchmark_cifar_speed.py`: inference and training-step timing, no checkpoints needed.
- `imagenet/`: ImageNet-1k JiT-B model, training and speed scripts.
- `results/`: classification evidence, spectra and latency data.
- `docs/`, `tests/`, `verification/`: protocols, sanity tests and equivalence checks.

## Acknowledgement and Citation

This implementation is based on the public code of **Vision Transformer for
Small-Size Datasets** (SPT/LSA ViT), with modifications for applying Newton–Schulz
transformations to Transformer attention outputs. SPT and LSA are disabled in
the reported experiments.

Upstream: [aanna0701/SPT_LSA_ViT](https://github.com/aanna0701/SPT_LSA_ViT).

```bibtex
@article{lee2021vision,
  title={Vision Transformer for Small-Size Datasets},
  author={Lee, Seung Hoon and Lee, Seunghyun and Song, Byung Cheol},
  journal={arXiv preprint arXiv:2112.13492},
  year={2021}
}
```

Microsoft's Swin copyright/MIT notice, the Facebook sampler's CC-by-NC notice
and other third-party credits are preserved. The ImageNet model is adapted from
[LTH14/JiT](https://github.com/LTH14/JiT) (MIT), its training script from
[NVlabs/GCVit](https://github.com/NVlabs/GCVit) (non-commercial). No repository-wide
license is asserted; see [attribution and licensing](docs/UPSTREAM.md).
