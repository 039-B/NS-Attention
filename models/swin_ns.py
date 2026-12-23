import torch
from .swin import SwinTransformer, WindowAttention

def _newton_schulz_step(x, small_gram=False):
    """Normalize, apply one NS step, and restore each matrix's norm.

    small_gram: for tall matrices (rows > cols), use the identity
    (X X^T)^k X = X (X^T X)^k and build the smaller [cols, cols] Gram.
    Mathematically exact; only floating-point rounding differs.
    """
    original_norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / original_norm.clamp_min(1e-06)
    a = 3.4445
    b = -4.775
    c = 2.0315
    if small_gram and x.shape[-2] > x.shape[-1]:
        G = x.mT @ x
        x = a * x + x @ (b * G + c * G @ G)
    else:
        A = x @ x.mT
        BB = b * A + c * A @ A
        x = a * x + BB @ x
    return x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-06) * original_norm

def feature_axis_ns(x, small_gram=False):
    """Apply NS independently to [head_dim, tokens] in every window/head."""
    x = x.transpose(-2, -1)
    x = _newton_schulz_step(x, small_gram=small_gram)
    return x.transpose(-2, -1)

class NSWindowAttention(WindowAttention):
    # Each window/head matrix is [head_dim, tokens] = [32, 16], so NS uses the
    # 16x16 Gram X^T X instead of the 32x32 X X^T. Set False to reproduce the
    # original 32x32 computation bit for bit.
    ns_small_gram = True

    def forward(self, x, mask=None):
        """Match baseline WindowAttention, adding Feature NS before head merging."""
        (B_, N, C) = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        (q, k, v) = (qkv[0], qkv[1], qkv[2])
        if not self.is_LSA:
            q = q * self.scale
        else:
            q = torch.mul(q, self.scale.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand((B_, self.num_heads, 1, 1)))
        attn = q @ k.transpose(-2, -1)
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            if self.is_LSA:
                attn[:, :, self.mask[:, 0], self.mask[:, 1]] = self.inf
            attn = self.softmax(attn)
        else:
            if self.is_LSA:
                attn[:, :, self.mask[:, 0], self.mask[:, 1]] = self.inf
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = attn @ v
        x = feature_axis_ns(x, small_gram=self.ns_small_gram)
        x = x.transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinNS(SwinTransformer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for layer in self.layers:
            for block in layer.blocks:
                block.attn.__class__ = NSWindowAttention
