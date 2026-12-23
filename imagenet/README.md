# ImageNet-1k: NS-Attention in JiT-B

A ViT-B-scale classifier with and without NS-Attention, trained with the same
script and settings. NS is one extra line in the attention module
([model_jit.py](model_jit.py), operator in [ns_attention.py](ns_attention.py)):

```python
x = scaled_dot_product_attention(q, k, v, ...)  # [B, heads, tokens, head_dim]
x = ns_attention(x)                             # added
x = x.transpose(1, 2).reshape(B, N, C)
```

## Run

ImageNet-1k in ImageFolder layout (`train/<class>/`, `val/<class>/`), one CUDA GPU,
from the repository root:

```bash
python imagenet/train.py --config imagenet/jit_b.yml --model jit_b_patch32    --data_dir /path/to/imagenet --output outputs/imagenet
python imagenet/train.py --config imagenet/jit_b.yml --model jit_b_patch32_ns --data_dir /path/to/imagenet --output outputs/imagenet
```

Per-epoch EMA validation accuracy is written to `summary.csv` in the output
folder. Speed, with random inputs and no dataset:

```bash
python imagenet/benchmark_speed.py --out outputs/imagenet_speed.json
```

## Setting

JiT-B, 256x256 input, patch size 32 (64 tokens), depth 12, width 768, 12 heads,
average pooling. Batch 480, AdamW, learning rate 1e-4 (constant in practice: the
`step` schedule only acts with `--lr-ep`), weight decay 0.05, gradient-norm
clipping 5.0, AMP, `torch.compile`, model EMA 0.9998, seed 42. Augmentation:
RandAugment (`rand-m9-mstd0.5-inc1`), Mixup 0.8, CutMix 1.0, random erasing 0.25,
label smoothing 0.1. The recorded arguments of the two runs differ only in dataset
path and experiment name; they ran on different machines.

## Results

Validation accuracy (%) of the EMA weights at epoch index 100, **single seed**:

| | Standard | NS Attention | Gain |
|---|---:|---:|---:|
| Top-1 | 73.25 | 74.17 | +0.92 pp |
| Top-5 | 90.86 | 91.54 | +0.67 pp |

The runs were configured for 310 epochs and stopped early (last logged epoch
index: Standard 103, NS 105), so these are intermediate, not converged, results.
Logs: [Standard](../results/imagenet/jit_b_standard.csv),
[NS](../results/imagenet/jit_b_ns.csv).

Speed on one RTX PRO 5000 (PyTorch 2.8.0, batch 480, FP16 AMP, `torch.compile`,
three rounds; [raw data](../results/imagenet/jit_b_speed_rtxpro5000.json)):

| | Standard | NS Attention | Increase |
|---|---:|---:|---:|
| Inference | 59.2 ms/batch | 74.4 ms/batch | +25.7% |
| Training step | 161.0 ms/batch | 199.1 ms/batch | +23.6% |

## Relation to the code that produced these numbers

The results above come from an earlier version of the model file, which still
contained layers of the generative JiT that the classifier never uses (block-wise
adaLN modulation and an in-context embedding). They are removed here, so the
trainable parameter count is 86.3M instead of 128.9M; the 42.5M removed parameters
received no gradient. With shared weights, both versions gave identical outputs and
gradients for Standard and NS in a CPU FP32 check. Random initialization
consumes random numbers differently, so the same seed does not repeat the original
runs exactly.

## Sources and licenses

- `model_jit.py` is adapted from [LTH14/JiT](https://github.com/LTH14/JiT), MIT
  ([license](../third_party/JIT_LICENSE.txt)).
- `train.py` and `scheduler/` come from [NVlabs/GCVit](https://github.com/NVlabs/GCVit)
  under the Nvidia Source Code License-NC, **non-commercial use only**
  ([license](../third_party/GCVIT_LICENSE.txt)).
