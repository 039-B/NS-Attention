"""Run one or more formal paper configurations, sequentially; never overwrite a run."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone', choices=['vit', 'swin'], required=True)
    p.add_argument('--dataset', choices=['CIFAR10', 'CIFAR100'], required=True)
    p.add_argument('--configuration', choices=['standard', 'ns', 'ns_k2'], required=True)
    p.add_argument('--seeds', type=int, nargs='+', choices=[0, 1, 3], default=[0, 1, 3])
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    runs = json.loads((ROOT / 'configs/formal_runs.json').read_text())
    for seed in args.seeds:
        matches = [r for r in runs if r['backbone'] == args.backbone and r['dataset'] == args.dataset
                   and r['configuration'] == args.configuration and r['seed'] == seed]
        if len(matches) != 1:
            p.error('No recorded formal run for this configuration (Swin K=2 is not included).')
        run = matches[0]
        save_dir = Path(run['checkpoint']).parent
        tag = run['run_id']
        command = [sys.executable, '-u', 'main.py', '--model', run['model'], '--dataset', args.dataset,
                   '--heads', '12', '--seed', str(seed), '--epochs', '100', '--batch_size', '128',
                   '--lr', '0.001', '--gpu', str(args.gpu), '--print-freq', '50', '--tag', tag, '--output-dir', str(save_dir)]
        print(' '.join(repr(v) for v in command), flush=True)
        if args.dry_run:
            continue
        log = ROOT / 'outputs/training' / (run['run_id'] + '.log')
        if (ROOT / save_dir).exists() or log.exists():
            raise FileExistsError('Refusing to overwrite an existing run or log')
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('x') as handle:
            subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
