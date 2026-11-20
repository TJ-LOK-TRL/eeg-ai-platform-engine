"""
Validate a neural model for CUDA graph training (src/training/cuda_graphs.py) and register it.

Trains the model twice on one dataset with the benchmark runner - eager (EEG_CUDA_GRAPHS=off)
and graphed (EEG_CUDA_GRAPHS=force), each in its own subprocess so a failing capture cannot take
this script down - and compares every subject's predictions bit-for-bit. On success, and only if
every graphed fit really ran graphed (no fallback to eager), the model's source fingerprint is
written to the registry, after which 'auto' mode (the default) uses graphs for it everywhere.

Usage:
    python scripts/validate_cuda_graphs.py --config configs/benchmark/full_10seeds_all.yaml \\
        --model EEGEncoder --dataset BNCICompIII3a [--subjects 1 2 3] [--registry PATH]

The model and dataset entries are taken from --config as they are (checkpointing removed), with
the config's evaluation, seed 42 by default. Registry: EEG_CUDA_GRAPHS_REGISTRY (environment or .env),
default configs/cuda_graphs_validated.yaml.
"""

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _worker(config_path: str, report_path: str) -> None:
    sys.path.insert(0, str(ROOT))
    from src.benchmark import BenchmarkRunner
    from src.benchmark.yaml_loader import BenchmarkYamlLoader
    from src.training import cuda_graphs
    BenchmarkRunner(BenchmarkYamlLoader.load(config_path)).run()
    Path(report_path).write_text(json.dumps(cuda_graphs.REPORT))


def _without_checkpoints(spec):
    """The spec without checkpoint callbacks: both runs must start from scratch."""
    if isinstance(spec, dict):
        return {k: _without_checkpoints(v) for k, v in spec.items()}
    if isinstance(spec, list):
        return [_without_checkpoints(v) for v in spec if not (isinstance(v, dict) and len(v) == 1
                                                               and 'Checkpoint' in next(iter(v)))]
    return spec


def _predictions(output_dir: str) -> dict:
    files = [f for f in glob.glob(f'{output_dir}/.cache/*__*.json')]
    if len(files) != 1:
        raise RuntimeError(f'expected one result in {output_dir}/.cache, found {len(files)}')
    result = json.load(open(files[0]))['result']['result']
    return {k: v['y_pred'] for k, v in result['per_subject_results'].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', required=True, help='model entry name in --config')
    ap.add_argument('--dataset', required=True, help='dataset entry name in --config')
    ap.add_argument('--subjects', type=int, nargs='*')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--registry', help='default: EEG_CUDA_GRAPHS_REGISTRY (.env) or configs/cuda_graphs_validated.yaml')
    ap.add_argument('--_worker', nargs=2, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._worker:
        _worker(*args._worker)
        return

    full = yaml.safe_load(open(args.config))
    model = _without_checkpoints(next(m for m in full['models'] if m['name'] == args.model))
    model.pop('datasets', None)
    dataset = next(d for d in full['datasets'] if d['name'] == args.dataset)
    if args.subjects:
        (params,) = dataset['dataset'].values()
        params['subjects'] = args.subjects

    work = Path(tempfile.mkdtemp(prefix=f'validate_cuda_graphs_{args.model}_'))
    runs = {}
    for mode in ('off', 'force'):
        cfg = {'name': f'validate_cuda_graphs_{mode}', 'output_dir': str(work / mode), 'seeds': [args.seed],
               'skip_errors': False, 'verbose': 0, 'evaluation': full['evaluation'], 'datasets': [dataset],
               'models': [model]}
        cfg_path, report_path = work / f'{mode}.yaml', work / f'{mode}_report.json'
        yaml.safe_dump(cfg, open(cfg_path, 'w'), sort_keys=False)
        print(f'[{mode}] training {args.model} on {args.dataset} ...', flush=True)
        t = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, __file__, '--config', args.config, '--model', args.model, '--dataset', args.dataset,
             '--_worker', str(cfg_path), str(report_path)],
            env={**os.environ, 'EEG_CUDA_GRAPHS': mode}, cwd=ROOT,
            stdout=open(work / f'{mode}.log', 'w'), stderr=subprocess.STDOUT,
        )
        runs[mode] = {'seconds': time.perf_counter() - t, 'returncode': proc.returncode, 'report': report_path}
        print(f'[{mode}] done in {runs[mode]["seconds"]:.0f}s (exit {proc.returncode}, log {work / f"{mode}.log"})')
        if proc.returncode != 0:
            print(f'FAILED: the {mode} run crashed - see its log. Not registered.')
            sys.exit(1)

    report = json.loads(runs['force']['report'].read_text())
    entry = report.get(next(iter(report), ''), {}) if len(report) == 1 else None
    if not entry:
        print(f'FAILED: unexpected graph report {report}. Not registered.')
        sys.exit(1)
    name = next(iter(report))
    eager, graphed = _predictions(str(work / 'off')), _predictions(str(work / 'force'))
    differing = [k for k in eager if eager[k] != graphed.get(k)]
    fallbacks = {k: entry.get(k, 0) for k in ('eager_fits', 'not_graphable', 'mismatches') if entry.get(k, 0)}
    print(f'{name}: {entry.get("graphed_fits", 0)} graphed fits, fallbacks {fallbacks or "none"}, '
          f'subjects with identical predictions {len(eager) - len(differing)}/{len(eager)}, '
          f'speedup {runs["off"]["seconds"] / runs["force"]["seconds"]:.2f}x (wall, incl. data loading)')
    if differing or fallbacks or not entry.get('graphed_fits'):
        print('FAILED: not bit-identical or not fully graphed. Not registered.')
        sys.exit(1)

    import torch
    sys.path.insert(0, str(ROOT))
    from src.training import cuda_graphs
    registry_path = Path(args.registry) if args.registry else cuda_graphs.registry_path()
    registry = (yaml.safe_load(registry_path.read_text()) or {}) if registry_path.exists() else {}
    registry[name] = {
        'source_hash': entry['source_hash'],
        'validated_on': f'{args.dataset}, subjects {sorted(eager)}, seed {args.seed}',
        'date': datetime.date.today().isoformat(),
        'torch': str(torch.__version__),
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        '# Architectures validated bit-for-bit for CUDA graph training (src/training/cuda_graphs.py).\n'
        '# Written by scripts/validate_cuda_graphs.py - do not edit by hand.\n'
        + yaml.safe_dump(registry, sort_keys=True))
    print(f'PASSED: {name} registered in {registry_path}')


if __name__ == '__main__':
    main()
