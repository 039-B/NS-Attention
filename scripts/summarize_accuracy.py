"""Rebuild Final-only summary from the included formal evidence; no training."""
import csv
import json
from pathlib import Path
import statistics
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]


def main():
    groups = defaultdict(list)
    for run in json.loads((ROOT / 'configs/formal_runs.json').read_text()):
        source = ROOT / run['history']
        if source.suffix == '.csv':
            with source.open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 100
            final = float(rows[-1]['V Top-1'])
        else:
            lines = [line for line in source.read_text().splitlines()
                     if line.startswith('| `final_weights.pth` |')]
            assert len(lines) == 1
            final = float(lines[0].split('|')[3].strip().rstrip('%'))
        assert final == run['final_accuracy'], run['run_id']
        groups[(run['backbone'], run['dataset'], run['configuration'])].append(final)
    results = []
    for (backbone, dataset, configuration), values in sorted(groups.items()):
        results.append(dict(backbone=backbone, dataset=dataset, configuration=configuration,
            seeds='0,1,3', mean_final=statistics.mean(values), sample_sd=statistics.stdev(values),
            improvement_pp=statistics.mean(values)-statistics.mean(groups[(backbone,dataset,'standard')])))
    dest = ROOT / 'outputs/accuracy/summary.csv'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (ROOT / 'results/accuracy/summary.csv').open() as f:
        archived = list(csv.DictReader(f))
    assert len(archived) == len(results)
    for expected, actual in zip(archived, results):
        for field in ('mean_final', 'sample_sd', 'improvement_pp'):
            assert abs(float(expected[field])-actual[field]) < 1e-12
    print('All 30 Final accuracies and 10 summaries verified:', dest)


if __name__ == '__main__':
    main()
