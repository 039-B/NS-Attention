"""CIFAR Standard vs Feature NS K=1 speed (ViT and Swin) on one GPU.

Run from the repository root. No dataset or checkpoint is needed.

Inference follows the paper protocol (docs/PROTOCOL.md): batch 128,
FP32, no compile, eval + inference_mode, fixed GPU-resident input, 50 warmup +
200 timed iterations per round, 3 rounds with alternating order, CUDA events,
forward only; mean latency over all timed iterations. Difference: weights are a
shared random init (no checkpoint needed); speed does not depend on weight values.
Also measures one FP32 training step (forward + CE + backward + AdamW).
"""
import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models.create_model import create_model

PAIRS = {
    'vit': ('vit', 'vit_ns'),
    'swin': ('swin', 'swin_ns'),
}


def build(name):
    args = SimpleNamespace(model=name, sd=0.1, is_SPT=False, is_LSA=False, heads=12)
    return create_model(32, 100, args)


def timed(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        end.synchronize()
        out.append(start.elapsed_time(end))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--iterations', type=int, default=200)
    p.add_argument('--train-iterations', type=int, default=100)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--out', default='', help='optional JSON output path')
    a = p.parse_args()

    dev = torch.device('cuda')
    x = torch.randn(a.batch_size, 3, 32, 32, device=dev)
    y = torch.randint(0, 100, (a.batch_size,), device=dev)
    result = {'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'args': vars(a), 'architectures': {}}

    for arch, (std_name, ns_name) in PAIRS.items():
        torch.manual_seed(0)
        models = {'standard': build(std_name)}
        models['ns'] = build(ns_name)
        models['ns'].load_state_dict(models['standard'].state_dict(), strict=True)
        params = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
        opts = {k: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05) for k, m in models.items()}
        infer = {k: [] for k in models}
        train = {k: [] for k in models}

        for r in range(a.rounds):
            order = ['standard', 'ns'] if r % 2 == 0 else ['ns', 'standard']
            for k in order:
                m = models[k].to(dev)
                opt = opts[k]
                m.eval()

                def f_infer():
                    with torch.inference_mode():
                        m(x)
                infer[k].append(timed(f_infer, a.warmup, a.iterations))

                m.train()

                def f_train():
                    loss = F.cross_entropy(m(x), y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                train[k].append(timed(f_train, a.warmup, a.train_iterations))
                m.to('cpu')
                torch.cuda.empty_cache()
            print(f'{arch} round {r}: ' + '  '.join(
                f'{k} infer {statistics.fmean(infer[k][-1]):.2f} train {statistics.fmean(train[k][-1]):.2f} ms'
                for k in order), flush=True)

        summ = {'params': params}
        for kind, d in (('infer', infer), ('train', train)):
            s = statistics.fmean([t for rr in d['standard'] for t in rr])
            n = statistics.fmean([t for rr in d['ns'] for t in rr])
            summ[kind] = {'standard_ms': s, 'ns_ms': n, 'overhead_pct': 100 * (n / s - 1),
                          'round_means_standard': [statistics.fmean(rr) for rr in d['standard']],
                          'round_means_ns': [statistics.fmean(rr) for rr in d['ns']]}
        result['architectures'][arch] = summ

    print(f"\nGPU {result['device']}, torch {result['torch']}, batch {a.batch_size}, FP32, no compile")
    for arch, summ in result['architectures'].items():
        print(f"{arch:4s} params: Standard {summ['params']['standard']:,}   NS {summ['params']['ns']:,}")
        for kind in ('infer', 'train'):
            s = summ[kind]
            print(f"{arch:4s} {kind:5s}: Standard {s['standard_ms']:7.2f} ms   NS {s['ns_ms']:7.2f} ms   "
                  f"NS overhead {s['overhead_pct']:+6.1f}%")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
