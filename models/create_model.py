from .vit import ViT
from .swin import SwinTransformer
from .vit_ns import ViTNS
from .vit_ns_k2 import ViTNSK2
from .swin_ns import SwinNS

MODELS = ['vit', 'vit_ns', 'vit_ns_k2', 'swin', 'swin_ns']

def create_model(img_size, n_classes, args):
    if args.model not in MODELS:
        raise ValueError('Model outside publication scope')
    if img_size != 32 or n_classes not in (10, 100):
        raise ValueError('This release supports CIFAR-10/100 only')
    if getattr(args, 'is_SPT', False) or getattr(args, 'is_LSA', False):
        raise ValueError('Formal results do not enable SPT or LSA')
    if args.model in ('swin','swin_ns'):
        cls = SwinTransformer if args.model == 'swin' else SwinNS
        return cls(img_size=32, window_size=4, drop_path_rate=args.sd,
                   patch_size=2, mlp_ratio=2, depths=[2,6,4], num_heads=[3,6,12],
                   num_classes=n_classes, is_SPT=False, is_LSA=False)
    heads = args.heads if args.heads is not None else 12
    if heads != 12:
        raise ValueError('Formal ViT protocol uses 12 heads')
    cls = {'vit': ViT, 'vit_ns': ViTNS,
           'vit_ns_k2': ViTNSK2}[args.model]
    return cls(img_size=32, patch_size=4, num_classes=n_classes, dim=192,
               mlp_dim_ratio=2, depth=9, heads=12, dim_head=16,
               stochastic_depth=args.sd, is_SPT=False, is_LSA=False)
