# Swin Standard vs Feature-only NS spectral analysis

Completed using `analyze_swin_feature_eigenvalues.py`. No training or model
source changes. Twelve final_weights.pth checkpoints (2 datasets x 3 seeds x
2 conditions); exact paths and runtime block shapes are in metadata.json.

Protocol: CIFAR-10/100, Seeds 0/1/3, LayerNorm, eval + inference_mode, first
5 unshuffled test batches of 32 images (indices 0–159). CPU FP32 forward;
FP64 spectral computation. All 60 hooked/unhooked batch comparisons were
elementwise identical (maximum logits error zero).

Both models use `block.attn.proj` forward-pre-hooks. This is raw weighted-value
aggregation for Standard and post-Feature-NS/post-norm-restoration for NS.
Only read-only capture hooks are used. The NS family is
`swin_ns` (Feature-view NS, K=1).

Reuses `analyze_feature_ns_eigenvalues.spectrum_metrics` unchanged:
feature-by-token M; G=M M^T; eigvalsh in descending order; clamp numerical
negative eigenvalues to zero; normalize each spectrum by its own trace.
Metrics: leading normalized eigenvalue, exp(eigenvalue entropy), population
SD of each normalized spectrum. Metrics are averaged AFTER computing them
per matrix; effective rank is not computed from the mean spectrum.

Shapes: stages have 2/6/4 blocks, 3/6/12 heads, 16/4/1 windows per image.
Every matrix is [32,16], hence 32 eigenvalues with rank at most 16. Numerical
zeros are retained. Stage 1 shifts: 0,2; stage 2: 0,2,0,2,0,2; stage 3: all 0.
The final stage's spatial resolution equals its 4x4 window, disabling shifts.

Primary aggregation follows ViT's equal-block convention: average matrices
within each block, then 12 blocks equally per seed, then 3 seeds equally.
The aggregate_summary.csv SD is sample SD across three seed means. In
per_seed_summary.csv the SD fields describe variation across block means,
not across seeds. Each condition/dataset contains 138,240 matrix spectra.
Stage summaries average blocks within stage, then seeds. Spectra are exported
per seed/block and by stage. Every exported stage mean spectrum sums to one.
Secondary matrix-weighted aggregation also supports all three directions in
both datasets; it is provided separately, not mixed with primary results.

## Primary results (mean across seeds)

| Dataset | Condition | Leading eigenvalue | Effective rank | Spectrum SD |
|---|---|---:|---:|---:|
| CIFAR-10 | Standard | 0.781933 | 2.213318 | 0.139554 |
| CIFAR-10 | NS post | 0.639879 | 3.038438 | 0.119899 |
| CIFAR-100 | Standard | 0.788885 | 2.188991 | 0.140680 |
| CIFAR-100 | NS post | 0.611115 | 3.130645 | 0.116656 |

All 6 dataset-seed combinations and all 18 dataset-seed-stage combinations
have lower leading eigenvalue, higher effective rank and lower spectrum SD.

| Level | Dataset | Lower leading | Higher effective rank | Lower SD | All three |
|---|---|---:|---:|---:|---:|
| Seed-block | CIFAR-10 | 33/36 | 33/36 | 33/36 | 33/36 |
| Seed-block | CIFAR-100 | 36/36 | 36/36 | 35/36 | 35/36 |
| Block, seeds averaged | CIFAR-10 | 12/12 | 12/12 | 11/12 | 11/12 |
| Block, seeds averaged | CIFAR-100 | 12/12 | 12/12 | 12/12 | 12/12 |

Exceptions: CIFAR-10 Seed 1 Stage 1 Block 1, Seed 1 Stage 2 Block 3, and
Seed 3 Stage 1 Block 1 reverse all three directions. CIFAR-100 Seed 0 Stage 1
Block 1 reverses SD only (0.159677539 -> 0.159702315). With seeds averaged,
CIFAR-10 Stage 1 Block 1 reverses SD only (0.164187501 -> 0.164195834).

Conclusion: the spectral flattening observed in ViT also holds for Swin at
the aggregate and stage levels on both tested datasets, consistently across
all three seeds, with a small number of block-level exceptions. This compares
two separately trained checkpoint families, so it does not isolate the
instantaneous causal effect of NS from training adaptation.
