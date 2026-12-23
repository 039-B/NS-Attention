# Classification version of JiT ("Just image Transformers"), adapted from
# https://github.com/LTH14/JiT (MIT License, Copyright (c) 2025 Tianhong Li;
# see ../third_party/JIT_LICENSE.txt). That code in turn references:
#   SiT: https://github.com/willisma/SiT
#   Lightning-DiT: https://github.com/hustvl/LightningDiT
#
# Changes from the generative model: no timestep/class conditioning, in-context
# tokens, rotary embedding or pixel output; average pooling and a linear head
# instead; optional NS-Attention on the attention output.
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models import build_model_with_cfg, register_model

from ns_attention import ns_attention


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        result = self.weight * hidden_states
        return result.to(input_dtype)


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """Fixed sin-cos position embedding, [grid_size * grid_size, embed_dim]."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.stack(np.meshgrid(grid_w, grid_h), axis=0)  # here w goes first
    grid = grid.reshape([2, 1, grid_size, grid_size])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega
    out = np.einsum('m,d->md', pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class BottleneckPatchEmbed(nn.Module):
    """Image to patch embedding through a low-dimensional bottleneck."""

    def __init__(self, img_size, patch_size, in_chans, pca_dim, embed_dim):
        super().__init__()
        self.img_size = img_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=True)

    def forward(self, x):
        assert x.shape[-2:] == (self.img_size, self.img_size), \
            f"Input image size {tuple(x.shape[-2:])} doesn't match model ({self.img_size})."
        return self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)


def scaled_dot_product_attention(query, key, value, dropout_p=0.0):
    scale_factor = 1 / math.sqrt(query.size(-1))
    with torch.cuda.amp.autocast(enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = F.dropout(attn_weight, dropout_p, training=dropout_p > 0)
    return attn_weight @ value


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, attn_drop=0., proj_drop=0., ns=False):
        super().__init__()
        self.num_heads = num_heads
        self.ns = ns
        head_dim = dim // num_heads
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        x = scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.)
        if self.ns:
            x = ns_attention(x)  # [B, heads, tokens, head_dim]
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.ffn_dropout(F.silu(x1) * x2))


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0, ns=False):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, attn_drop=attn_drop, proj_drop=proj_drop, ns=ns)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio), drop=proj_drop)

    @torch.compile
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class JiT(nn.Module):
    """JiT encoder with average pooling and a linear classifier."""

    def __init__(self, input_size=256, patch_size=32, in_chans=3, hidden_size=768, depth=12,
                 num_heads=12, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0, num_classes=1000,
                 bottleneck_dim=128, ns=False):
        super().__init__()
        self.num_classes = num_classes
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_chans, bottleneck_dim, hidden_size)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.x_embedder.num_patches, hidden_size), requires_grad=False)
        # Dropout, if any, only in the middle half of the blocks.
        middle = range(depth // 4, depth // 4 * 3)
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     attn_drop=attn_drop if i in middle else 0.0,
                     proj_drop=proj_drop if i in middle else 0.0, ns=ns)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, num_classes) if num_classes > 0 else nn.Identity()
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch embedding like nn.Linear (instead of nn.Conv2d).
        for proj in (self.x_embedder.proj1, self.x_embedder.proj2):
            w = proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)

    def forward(self, x):
        x = self.x_embedder(x) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))


@register_model
def jit_b_patch32(pretrained=False, **kwargs):
    """Standard JiT-B classifier (256x256 input, patch size 32)."""
    return build_model_with_cfg(JiT, 'jit_b_patch32', pretrained, **kwargs)


@register_model
def jit_b_patch32_ns(pretrained=False, **kwargs):
    """The same model with NS-Attention in every block."""
    return build_model_with_cfg(JiT, 'jit_b_patch32_ns', pretrained, ns=True, **kwargs)
