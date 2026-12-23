"""Standard vs NS JiT-B speed on one GPU.

Run as: python imagenet/benchmark_speed.py

Same weights, same fixed GPU batch, AMP fp16 + torch.compile (as in training).
Measures one training step (forward + backward + AdamW, GradScaler) and inference
forward. Excludes data loading. Models alternate within each round; median of
per-round medians is reported.
"""
import argparse
import json
import statistics
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings('ignore')
from model_jit import JiT  # noqa: E402


def build(ns, state):
    model = JiT(ns=ns).cuda()
    if state is not None:
        model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    return model, opt, torch.cuda.amp.GradScaler()


def train_step(model, opt, scaler, x, y):
    with torch.cuda.amp.autocast():
        loss = F.cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()


def infer_step(model, x):
    with torch.no_grad(), torch.cuda.amp.autocast():
        model(x)


def timed(fn, iters):
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-size', type=int, default=480)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--iters', type=int, default=100)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--out', default='')
    a = p.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    m_std, o_std, s_std = build(False, None)
    m_ns, o_ns, s_ns = build(True, m_std.state_dict())
    models = {'standard': (m_std, o_std, s_std), 'ns': (m_ns, o_ns, s_ns)}
    x = torch.randn(a.batch_size, 3, 256, 256, device='cuda')
    y = torch.randint(0, 1000, (a.batch_size,), device='cuda')

    res = {k: {'train': [], 'infer': []} for k in models}
    for name, (m, o, s) in models.items():  # compile + warm up both first
        m.train()
        for _ in range(a.warmup):
            train_step(m, o, s, x, y)
        m.eval()
        for _ in range(a.warmup):
            infer_step(m, x)
    torch.cuda.synchronize()

    for r in range(a.rounds):
        order = list(models) if r % 2 == 0 else list(models)[::-1]
        for name in order:
            m, o, s = models[name]
            m.train()
            res[name]['train'].append(timed(lambda: train_step(m, o, s, x, y), a.iters))
            m.eval()
            res[name]['infer'].append(timed(lambda: infer_step(m, x), a.iters))
        print(f'round {r}: ' + '  '.join(
            f"{n} train {res[n]['train'][-1]:.1f} ms infer {res[n]['infer'][-1]:.1f} ms" for n in order))

    print(f'\nGPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}, batch {a.batch_size}, AMP fp16, torch.compile')
    params = {k: sum(p.numel() for p in m.parameters()) for k, (m, _, _) in models.items()}
    print(f"params: Standard {params['standard']:,}   NS {params['ns']:,}")
    summary = {'params': params}
    for kind in ('train', 'infer'):
        std = statistics.median(res['standard'][kind])
        ns = statistics.median(res['ns'][kind])
        summary[kind] = {'standard_ms': std, 'ns_ms': ns, 'overhead_pct': 100 * (ns / std - 1),
                         'standard_img_s': a.batch_size / std * 1000, 'ns_img_s': a.batch_size / ns * 1000}
        print(f'{kind:5s}: Standard {std:7.1f} ms ({a.batch_size / std * 1000:6.0f} img/s)   '
              f'NS {ns:7.1f} ms ({a.batch_size / ns * 1000:6.0f} img/s)   NS overhead {100 * (ns / std - 1):+.1f}%')
    if a.out:
        with open(a.out, 'w') as f:
            json.dump({'args': vars(a), 'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                       'rounds': res, 'summary': summary}, f, indent=1)


if __name__ == '__main__':
    main()
