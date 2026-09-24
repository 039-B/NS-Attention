# Canonical full-test evaluation

Evaluated on 2026-08-07 with the corrected `evaluate.py` over all 10,000
CIFAR-10 test images.

| Weights | Correct | Top-1 | Loss |
|---|---:|---:|---:|
| `best.pth` | 9340/10000 | 93.40% | 0.306386 |
| `final_weights.pth` | 9342/10000 | 93.42% | 0.311981 |

The deleted legacy training logs used only the first 6,528 test images when
reporting validation metrics. The stored `best_acc1` metadata and the choice of
`best.pth` were therefore based on that partial metric. The weights themselves
remain valid.
