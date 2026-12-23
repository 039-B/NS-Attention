# Source attribution

The training framework and Standard ViT/Swin implementations derive from the
[SPT_LSA_ViT](https://github.com/aanna0701/SPT_LSA_ViT) repository accompanying:

Seung Hoon Lee, Seunghyun Lee, Byung Cheol Song.
*Vision Transformer for Small-Size Datasets*, arXiv:2112.13492 (2021).

Existing attribution/comments in copied files are retained. In particular,
`utils/sampler.py` carries a Facebook copyright and CC-by-NC notice, and augmentation code contains
its upstream credits. Dependencies such as timm, PyTorch and torchvision retain
their own licenses.

The upstream repository provides no repository-wide LICENSE. This copy therefore
does not invent a blanket MIT/Apache license. Upstream licensing and permission
to redistribute the combined code must be checked before public publication.
This file is provenance documentation, not a grant of permission.

The Microsoft/MIT and Ze Liu notices in `models/swin.py` are unchanged.
The corresponding Microsoft Swin license is included in
[third_party/SWIN_LICENSE.txt](../third_party/SWIN_LICENSE.txt); it applies to
that third-party material, not to the entire repository.
Source: https://github.com/microsoft/Swin-Transformer/blob/main/LICENSE

The exact applicable sampler CC-by-NC terms and upstream redistribution
permissions remain to be confirmed. Existing source headers are preserved.
`models/SPT.py` is retained as an import dependency, not an enabled experiment.

## ImageNet code

`imagenet/model_jit.py` is adapted from [LTH14/JiT](https://github.com/LTH14/JiT)
(MIT, Copyright (c) 2025 Tianhong Li); license in
[third_party/JIT_LICENSE.txt](../third_party/JIT_LICENSE.txt).

`imagenet/train.py` and `imagenet/scheduler/` come from
[NVlabs/GCVit](https://github.com/NVlabs/GCVit), Copyright (c) 2022, NVIDIA
Corporation, under the Nvidia Source Code License-NC, which permits only
non-commercial use of these files and derivatives; full text in
[third_party/GCVIT_LICENSE.txt](../third_party/GCVIT_LICENSE.txt). The scheduler
files are unchanged; changes to the training script are listed in its header.
Both carry Ross Wightman's (timm) credits, which are preserved.
