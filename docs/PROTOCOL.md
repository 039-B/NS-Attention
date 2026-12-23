# Formal protocols

## Accuracy provenance

ViT CIFAR-10 Standard Seed 0: **93.42%** comes from the recorded full-test
evaluation of `final_weights.pth` (9,342 correct out of 10,000). The historical
epoch training log is unavailable; no full epoch log is implied. Its retained
`results/accuracy/history/vit_cifar10_standard_seed0_FULL_EVAL.md` is the source.
Other classification entries use the final row of the retained 100-epoch log.
Public run labels and checkpoint directory names have been standardized;
numerical evidence and checkpoint hashes have not changed.

## Training

All configurations use input 32x32, batch size 128, seeds 0/1/3, 100 epochs,
AdamW (lr 0.001, weight decay 0.05, default betas 0.9/0.999), cosine schedule
with 10-epoch warm-up and minimum lr 1e-6. The original sampler and training
loop are retained. No AMP, gradient clipping or torch.compile is introduced.
Use the included code as the exact definition of the inherited protocol.

ViT: patch size 4, dim 192, depth 9, heads 12, head dim 16, MLP ratio 2,
class-token classifier, LayerNorm, dropout 0, stochastic-depth rate 0.1.
Swin: patch size 2, embed dim 96, depths [2,6,4], heads [3,6,12], window size 4,
MLP ratio 2, LayerNorm, dropout/attention dropout 0, maximum drop-path rate 0.1.
SPT and LSA are disabled. Shared upstream helper code is retained only as needed
for imports; the model factory rejects enabling SPT/LSA in this release.

Training augmentation: horizontal flip, padded random crop, CIFAR10Policy,
normalization, random erasing (0.25), Mixup/CutMix (combined selection probability
0.5; alpha/beta 1), label-smoothed cross-entropy and the inherited repeated-
augmentation sampler (ra=3). Do not interpret this as a new training recipe.
Check `main.py` and `utils/` for operation order and sampling semantics.

## Spectra

Use final weights, eval/inference_mode, test images 0–159 in five batches of
32 without shuffling. Standard/NS use exactly the same images. Capture the
head representation immediately before the output projection. For NS, the
Post-NS capture includes norm restoration. ViT also includes Pre-NS spectra.

Per matrix M (feature x token), compute eigvalsh(M M^T) in float64, sort
descending and clamp numerical negative eigenvalues to zero. Divide each
spectrum by its own trace BEFORE aggregation. The effective rank is the
exponential of eigenvalue-probability entropy, not singular-value entropy.
Spectrum SD uses population SD over eigenvalue positions. Calculate metrics
per matrix before averaging them; never derive effective rank from a mean curve.

ViT matrices are [16,65]. Swin matrices are [32,16] in all three stages;
rank is at most 16, and zero eigenvalues are retained. Swin has 12 blocks with
16/4/1 windows per image in stages 1/2/3 and 3/6/12 heads. The final stage has
no shifted windows because its spatial resolution equals the window size.

Primary aggregation: average matrices within a block, then weight blocks
equally. Seeds have equal weight. This differs from pooling all Swin matrices
because stages contain different window counts. A separately labelled
matrix-weighted Swin summary is supplied and agrees in direction.

Uncertainty columns have different meanings: ViT's inherited `all_block.csv`
sample SD is across seed-block means, whereas Swin `aggregate_summary.csv`
sample SD is across three seed means. Do not treat these SDs as interchangeable.
Both provide per-seed/block records for explicit further aggregation.

Swin's overall and every seed-stage comparison support flattening, but several
seed-block comparisons do not. Consult directional-count files and the Swin
result README. This is a comparison of trained model families, not an isolated
causal intervention on a fixed representation.

## Inference timing

FP32 on one RTX 4060 Laptop GPU; CIFAR-100, 32x32 input, eval/inference_mode.
Input is resident on GPU; data loading, transfers, loss and backward are excluded.
50 warm-ups, 200 measured iterations, three rounds, CUDA events and explicit
synchronization. Order alternates between Standard and NS. No torch.compile.

To isolate operator cost, Standard and NS receive the SAME final NS-trained
parameter/buffer state. This differs deliberately from the independently
trained Standard/NS checkpoint families used for accuracy and spectra.

`formal_results.*` contains the batch-128 benchmark. `batch_sweep_results.*`
contains the follow-up batch-size sweep; do not silently replace one experiment
with another. Iteration SD and round-mean SD are separately named in the data.
GPU telemetry/memory fields and raw round records remain in the JSON files.
Both predate the small-Gram Swin update and use the 32x32 Gram for Swin.
`small_gram_rtx4060_results.csv` repeats the batch-128 benchmark with the 16x16
Gram (now the default). Absolute latencies differ between the two sessions on
this laptop, so compare overheads within a file, not milliseconds across files.

`cifar_speed_rtxpro5000.json` comes from `benchmark_cifar_speed.py` on one RTX PRO
5000: same inference protocol, but a random input batch and shared random
initialization, plus 100 timed training steps per round (forward, cross-entropy,
backward, AdamW).

## Swin Gram form

The Swin accuracy, spectra and `source_equivalence.csv` records were produced with
the 32x32 Gram. The 16x16 form is mathematically identical but not bit-identical.
`verification/swin_small_gram_equivalence.csv` compares both on the CIFAR-100
checkpoints: full test accuracy, prediction agreement, maximum absolute logit
difference, and gradients of one batch. CIFAR-10 was not re-evaluated.
Set `NSWindowAttention.ns_small_gram = False` to recover the original computation.
