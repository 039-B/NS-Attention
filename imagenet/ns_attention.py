import torch


def ns_attention(x):
    """Feature-view NS-Attention (K=1, full gradient) on attn @ v output.

    x: [B, H, N, d] (output of scaled_dot_product_attention, before the
    head merge and output projection). Returns the same shape and dtype.

    Same math as models/vit_ns.py: each (sample, head) feature-by-token
    matrix X = x^T [d, N] is Frobenius-normalised, one Newton-Schulz step
    X <- a X + (b A + c A^2) X with A = X X^T is applied, and the original
    Frobenius norm is restored. Computed in fp32 with autocast disabled.
    """
    a = 3.4445
    b = -4.7750
    c = 2.0315
    with torch.cuda.amp.autocast(enabled=False):
        y = x.float()
        original_norm = y.norm(dim=(-2, -1), keepdim=True)
        y = y / original_norm.clamp_min(1e-6)
        if y.size(-1) <= y.size(-2):
            # d <= N: feature Gram A = X X^T = y^T y, [d, d].
            A = y.mT @ y
            BB = b * A + c * A @ A
            y = a * y + y @ BB
        else:
            # N < d: token Gram G = X^T X = y y^T, [N, N].
            G = y @ y.mT
            BB = b * G + c * G @ G
            y = a * y + BB @ y
        y = (
            y
            / y.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            * original_norm
        )
    return y.to(x.dtype)
