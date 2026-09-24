import torch
from torch import einsum, nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from .SPT import ShiftedPatchTokenization
from .ns_components import AttentionParameters, FeedForward, LayerNormPreNorm as PreNorm, init_weights, pair
from utils.drop_path import DropPath

class NSAttention(AttentionParameters):
    """Apply one NS iteration across features in each head."""

    def __init__(self, dim, num_patches, heads=8, dim_head=64, dropout=0.0, is_LSA=False):
        num_tokens = num_patches + 1
        if dim_head > num_tokens:
            raise ValueError(f'feature-axis NS requires dim_head <= number of tokens, got dim_head={dim_head} and tokens={num_tokens}')
        super().__init__(dim, num_patches, heads=heads, dim_head=dim_head, dropout=dropout, is_LSA=is_LSA)

    def forward(self, x):
        (batch_size, _, _, heads) = (*x.shape, self.heads)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        (q, k, v) = map(lambda tensor: rearrange(tensor, 'b n (h d) -> b h n d', h=heads), qkv)
        if self.mask is None:
            dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        else:
            scale = self.scale
            dots = torch.mul(einsum('b h i d, b h j d -> b h i j', q, k), scale.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand((batch_size, heads, 1, 1)))
            dots[:, :, self.mask[:, 0], self.mask[:, 1]] = -987654321
        attn = self.attend(dots)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        a = 3.4445
        b = -4.775
        c = 2.0315
        out_ns = out.transpose(-2, -1)
        original_norm = out_ns.norm(dim=(-2, -1), keepdim=True)
        out_ns = out_ns / original_norm.clamp_min(1e-06)
        for _ in range(1):
            A = out_ns @ out_ns.mT
            BB = b * A + c * A @ A
            out_ns = a * out_ns + BB @ out_ns
        out_ns = out_ns / out_ns.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-06) * original_norm
        out_ns = out_ns.transpose(-2, -1)
        out_ns = rearrange(out_ns, 'b h n d -> b n (h d)')
        return self.to_out(out_ns)

class NSTransformer(nn.Module):

    def __init__(self, dim, num_patches, depth, heads, dim_head, mlp_dim_ratio, dropout=0.0, stochastic_depth=0.0, is_LSA=False, pre_norm_cls=PreNorm):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.scale = {}
        for _ in range(depth):
            self.layers.append(nn.ModuleList([pre_norm_cls(num_patches, dim, NSAttention(dim, num_patches, heads=heads, dim_head=dim_head, dropout=dropout, is_LSA=is_LSA)), pre_norm_cls(num_patches, dim, FeedForward(dim, num_patches, dim * mlp_dim_ratio, dropout=dropout))]))
        self.drop_path = DropPath(stochastic_depth) if stochastic_depth > 0 else nn.Identity()

    def forward(self, x):
        for (index, (attn, ff)) in enumerate(self.layers):
            x = self.drop_path(attn(x)) + x
            x = self.drop_path(ff(x)) + x
            self.scale[str(index)] = attn.fn.scale
        return x

class ViTNSBase(nn.Module):

    def __init__(self, *, img_size, patch_size, num_classes, dim, depth, heads, mlp_dim_ratio, channels=3, dim_head=16, dropout=0.0, emb_dropout=0.0, stochastic_depth=0.0, is_LSA=False, is_SPT=False, pre_norm_cls=PreNorm):
        super().__init__()
        (image_height, image_width) = pair(img_size)
        (patch_height, patch_width) = pair(patch_size)
        self.num_patches = image_height // patch_height * (image_width // patch_width)
        self.patch_dim = channels * patch_height * patch_width
        self.dim = dim
        self.num_classes = num_classes
        if not is_SPT:
            self.to_patch_embedding = nn.Sequential(Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width), nn.Linear(self.patch_dim, self.dim))
        else:
            self.to_patch_embedding = ShiftedPatchTokenization(3, self.dim, patch_size, is_pe=True)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, self.dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = NSTransformer(self.dim, self.num_patches, depth, heads, dim_head, mlp_dim_ratio, dropout, stochastic_depth, is_LSA=is_LSA, pre_norm_cls=pre_norm_cls)
        self.mlp_head = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, self.num_classes))
        self.apply(init_weights)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        (batch_size, num_tokens, _) = x.shape
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=batch_size)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :num_tokens + 1]
        x = self.dropout(x)
        x = self.transformer(x)
        return self.mlp_head(x[:, 0])

from .ns_components import LayerNormPreNorm

class ViTNS(ViTNSBase):
    """Feature-axis full-gradient NS with LayerNorm blocks."""

    def __init__(self, **kwargs):
        super().__init__(
            pre_norm_cls=LayerNormPreNorm,
            **kwargs,
        )
