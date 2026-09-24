"""Swin Standard vs Feature-only NS: reuse the formal ViT spectral protocol."""
import json
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_feature_ns_eigenvalues import spectrum_metrics, write_csv
from spectral_protocol import build_test_loader, fixed_test_batches, model_args
from models.create_model import create_model
from models.swin_ns import NSWindowAttention


OUT = Path('outputs/spectra/swin')
METRICS = ('normalized_largest', 'effective_rank', 'normalized_std')


def aggregate(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    result = []
    for key, items in sorted(groups.items()):
        row = dict(zip(fields, key))
        row['num_groups'] = len(items)
        row['num_matrices'] = sum(r['num_matrices'] for r in items)
        for metric in METRICS:
            values = [r[metric] for r in items]
            row[metric] = float(np.mean(values))
            row[metric+'_sample_sd'] = float(np.std(values, ddof=1)) if len(values)>1 else 0.
        result.append(row)
    return result


def directions(rows, keys):
    groups = defaultdict(dict)
    for row in rows:
        groups[tuple(row[k] for k in keys)][row['condition']] = row
    result = []
    for key, pair in sorted(groups.items()):
        std, ns = pair['standard'], pair['ns_post']
        row = dict(zip(keys, key))
        for metric in METRICS:
            row[metric+'_standard'] = std[metric]
            row[metric+'_ns_post'] = ns[metric]
            row[metric+'_flattening'] = (ns[metric]>std[metric] if metric=='effective_rank'
                                         else ns[metric]<std[metric])
        row['all_three'] = all(row[m+'_flattening'] for m in METRICS)
        result.append(row)
    return result


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', default='./dataset')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'metadata.json').exists():
        raise FileExistsError('Refusing to overwrite previous analysis')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    rows, spectra, checks, checkpoints, shapes = [], [], [], [], []
    architecture = None
    for dataset in ('CIFAR10', 'CIFAR100'):
        batches = list(fixed_test_batches(build_test_loader(dataset, args.data_path, 32), 5))
        for seed in (0, 1, 3):
            for condition, name, configuration in (
                ('standard', 'swin', 'standard'),
                ('ns_post', 'swin_ns', 'ns')):
                checkpoint = Path('checkpoints') / f'swin_{dataset.lower()}_{configuration}_seed{seed}' / 'final_weights.pth'
                model = create_model(32, 10 if dataset=='CIFAR10' else 100, model_args(name)).eval()
                model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
                blocks = []
                for stage, layer in enumerate(model.layers, 1):
                    for block, module in enumerate(layer.blocks, 1):
                        assert isinstance(module.norm1, torch.nn.LayerNorm)
                        assert isinstance(module.norm2, torch.nn.LayerNorm)
                        assert isinstance(module.attn, NSWindowAttention) == (condition=='ns_post')
                        blocks.append((stage, block, module))
                signature = [(s,b,m.attn.dim,m.attn.num_heads,m.window_size,m.shift_size) for s,b,m in blocks]
                if architecture is None:
                    architecture = signature
                assert signature == architecture
                sums = {}
                with torch.inference_mode():
                    for batch_index, first, last, images, _ in batches:
                        plain = model(images)
                        captured, handles = {}, []
                        for stage, block, module in blocks:
                            def hook(_module, inputs, key=(stage,block)):
                                captured[key] = inputs[0].detach().clone()
                            handles.append(module.attn.proj.register_forward_pre_hook(hook))
                        try:
                            instrumented = model(images)
                        finally:
                            for handle in handles:
                                handle.remove()
                        exact = torch.equal(plain, instrumented)
                        checks.append(dict(dataset=dataset, seed=seed, condition=condition,
                            batch=batch_index, exact=exact, max_abs_error=float((plain-instrumented).abs().max())))
                        assert exact
                        for stage, block, module in blocks:
                            merged = captured[(stage,block)]
                            bw, tokens, channels = merged.shape
                            heads = module.attn.num_heads
                            dim = channels//heads
                            canonical = merged.reshape(bw,tokens,heads,dim).permute(0,2,1,3)
                            raw, normalized, metrics = spectrum_metrics(canonical, 1e-6)
                            if batch_index == 0:
                                shapes.append(dict(dataset=dataset, seed=seed, condition=condition,
                                    stage=stage, block=block, heads=heads, tokens_per_window=tokens,
                                    head_dimension=dim, windows_per_image=bw//len(images),
                                    window_size=module.window_size, shift_size=module.shift_size,
                                    shifted=bool(module.shift_size), spectrum_length=dim,
                                    input_resolution=list(module.input_resolution)))
                            key=(stage,block)
                            if key not in sums:
                                sums[key] = dict(count=0, spectrum=np.zeros(dim), **{m:0. for m in METRICS})
                            item=sums[key]
                            item['count'] += bw*heads
                            item['spectrum'] += normalized.reshape(-1,dim).sum(0).numpy()
                            for metric in METRICS:
                                item[metric] += float(metrics[metric].sum())
                for (stage,block), item in sums.items():
                    row=dict(dataset=dataset,seed=seed,condition=condition,stage=stage,block=block,
                             num_matrices=item['count'])
                    row.update({m:item[m]/item['count'] for m in METRICS})
                    rows.append(row)
                    spectrum=item['spectrum']/item['count']
                    assert abs(spectrum.sum()-1)<1e-12
                    for index,value in enumerate(spectrum,1):
                        spectra.append(dict(dataset=dataset,seed=seed,condition=condition,stage=stage,
                            block=block,eigenvalue_index=index,mean_normalized_eigenvalue=float(value)))
                checkpoints.append(dict(dataset=dataset,seed=seed,condition=condition,path=str(checkpoint)))
                print(dataset, seed, condition, 'complete', flush=True)
    per_seed=aggregate(rows, ('dataset','seed','condition'))
    summary=aggregate(per_seed, ('dataset','condition'))
    per_stage=aggregate(rows, ('dataset','seed','condition','stage'))
    block_mean=aggregate(rows, ('dataset','condition','stage','block'))
    stage_mean=aggregate(per_stage, ('dataset','condition','stage'))
    for filename, data in [('per_seed_block.csv',rows),('per_seed_summary.csv',per_seed),
                           ('aggregate_summary.csv',summary),('per_seed_stage.csv',per_stage),
                           ('per_block_summary.csv',block_mean),('per_stage_summary.csv',stage_mean),
                           ('mean_spectra_per_seed_block.csv',spectra),('instrumentation_checks.csv',checks)]:
        write_csv(OUT/filename,data)
    # Same block-equal aggregation as ViT, separately within each stage.
    spectrum_groups=defaultdict(list)
    for row in spectra:
        spectrum_groups[(row['dataset'],row['condition'],row['stage'],row['eigenvalue_index'])].append(row['mean_normalized_eigenvalue'])
    write_csv(OUT/'mean_normalized_spectra_by_stage.csv',[
        dict(dataset=k[0],condition=k[1],stage=k[2],eigenvalue_index=k[3],mean_normalized_eigenvalue=float(np.mean(v)))
        for k,v in sorted(spectrum_groups.items())])
    direction_counts={}
    for label, data, keys in [
        ('seed',per_seed,('dataset','seed')),
        ('seed_block',rows,('dataset','seed','stage','block')),
        ('seed_stage',per_stage,('dataset','seed','stage')),
        ('block',block_mean,('dataset','stage','block')),
        ('stage',stage_mean,('dataset','stage'))]:
        compared=directions(data,keys)
        write_csv(OUT/f'directions_{label}.csv',compared)
        direction_counts[label]={}
        for dataset in ('CIFAR10','CIFAR100','all'):
            selected=[r for r in compared if dataset=='all' or r['dataset']==dataset]
            direction_counts[label][dataset]=dict(total=len(selected),
                **{m:sum(r[m+'_flattening'] for r in selected) for m in METRICS},
                all_three=sum(r['all_three'] for r in selected))
    # Sensitivity to unequal numbers of windows/heads across stages: pooled-matrix secondary summary.
    weighted=[]
    for dataset in ('CIFAR10','CIFAR100'):
        for condition in ('standard','ns_post'):
            selected=[r for r in rows if r['dataset']==dataset and r['condition']==condition]
            n=sum(r['num_matrices'] for r in selected)
            weighted.append(dict(dataset=dataset,condition=condition,num_matrices=n,
                **{m:sum(r[m]*r['num_matrices'] for r in selected)/n for m in METRICS}))
    write_csv(OUT/'matrix_weighted_summary.csv',weighted)
    metadata=dict(checkpoints=checkpoints, shapes=shapes, device='cpu',forward_dtype='float32',
        spectrum_dtype='float64',eval=True,inference_mode=True,batch_size=32,num_batches=5,
        sample_indices=[0,159],shuffle=False,torch_version=torch.__version__,
        metric_implementation='analyze_feature_ns_eigenvalues.spectrum_metrics, unchanged',
        hook='block.attn.proj forward_pre_hook: Standard raw head output / Feature NS post norm restoration',
        aggregation='per-matrix normalized first; average all windows, heads and samples within block; equal blocks within seed; equal seeds within dataset, as in ViT. Aggregate SD is sample SD across 3 seed means.',
        stage_aggregation='equal blocks within stage per seed; equal seeds; spectra kept separate per stage',
        matrix_weighted_summary='secondary sensitivity check pooling matrices; not the primary ViT block-equal protocol',
        directions=direction_counts,instrumentation_all_exact=all(r['exact'] for r in checks))
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(dict(summary=summary,directions=direction_counts),indent=2))


if __name__=='__main__':
    main()
