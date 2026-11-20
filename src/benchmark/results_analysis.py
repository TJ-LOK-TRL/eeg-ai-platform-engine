# src/benchmark/results_analysis.py
r"""
Loads and aggregates benchmark results from the result cache (or a summary
CSV) into plain data structures - no HTML/DOCX involved.

Use this directly (e.g. from a notebook or a paper script) when you need the
numbers - per-model/per-dataset metrics, per-subject scores, subject
consistency analysis - without pulling in report_generator's rendering code.
report_generator imports this module for its data and only adds the
HTML/DOCX presentation layer on top.

Usage:
    from src.benchmark.results_analysis import load_from_cache, compute_subject_consistency

    data = load_from_cache(Path('reports/benchmark/mi/.cache'), metrics=['accuracy'])
    for c in data.by_dataset('BCICompIV2a'):
        print(c.model_name, c.per_subject_scores)

    consistency = compute_subject_consistency(data)
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ── available metrics ──────────────────────────────────────────────────────────

METRIC_NAMES = {
    'accuracy':          'Accuracy',
    'balanced_accuracy': 'Balanced Acc.',
    'f1_macro':          'F1 Macro',
    'f1_weighted':       'F1 Weighted',
    'kappa':             'Kappa',
    'mcc':               'MCC',
}

DEFAULT_METRICS = ['accuracy']

# chance level value per metric for n_classes
# accuracy/balanced_accuracy: 1/n_classes
# f1_macro: 1/n_classes (uniform random predictor)
# kappa: 0 (by definition - random agreement = 0)
# mcc: 0 (by definition - random = 0)
# f1_weighted: 1/n_classes (approximation)
def chance_value(metric: str, n_classes: int) -> Optional[float]:
    if n_classes <= 0:
        return None
    if metric in ('accuracy', 'balanced_accuracy', 'f1_macro', 'f1_weighted'):
        return 1.0 / n_classes
    if metric in ('kappa', 'mcc'):
        return 0.0
    return None


def compute_metric(y_true: List, y_pred: List, metric: str) -> float:
    """Compute a single metric from prediction lists."""
    import numpy as np
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score,
        cohen_kappa_score, f1_score, matthews_corrcoef,
    )
    yt = np.array(y_true)
    yp = np.array(y_pred)

    dispatch = {
        'accuracy':          lambda: accuracy_score(yt, yp),
        'balanced_accuracy': lambda: balanced_accuracy_score(yt, yp),
        'f1_macro':          lambda: f1_score(yt, yp, average='macro',    zero_division=0),
        'f1_weighted':       lambda: f1_score(yt, yp, average='weighted', zero_division=0),
        'kappa':             lambda: cohen_kappa_score(yt, yp),
        'mcc':               lambda: matthews_corrcoef(yt, yp),
    }
    if metric not in dispatch:
        raise ValueError(f'Unknown metric {metric!r}. Valid: {sorted(dispatch)}')
    return float(dispatch[metric]())


# ── data model ─────────────────────────────────────────────────────────────────

@dataclass
class CombinationMetrics:
    """
    Computed metrics for one model x dataset combination, aggregated across seeds.

    metric_values    : mean of per-seed means
    metric_stds      : std of per-seed means  (seed reproducibility)
    metric_subj_stds : mean of per-seed subject stds  (subject variability)
    n_seeds          : number of seeds aggregated
    """
    dataset_name:     str
    model_name:       str
    eval_method:      str
    metric_values:     Dict[str, float]
    metric_stds:       Dict[str, float]
    metric_subj_stds:  Dict[str, float] = field(default_factory=dict)
    per_subject_scores: Dict[str, float] = field(default_factory=dict)
    n_seeds:           int  = 1
    n_classes:         int  = 0
    status:            str  = 'OK'
    error:             str  = ''

    @property
    def failed(self) -> bool:
        return self.status != 'OK'

    @property
    def chance_level(self) -> Optional[float]:
        if self.n_classes > 0:
            return 1.0 / self.n_classes
        return None

    def get(self, metric: str) -> Optional[float]:
        v = self.metric_values.get(metric)
        return v if v is not None and not math.isnan(v) else None

    def get_std(self, metric: str) -> Optional[float]:
        """Std across seeds (reproducibility)."""
        v = self.metric_stds.get(metric)
        return v if v is not None and not math.isnan(v) else None

    def get_subj_std(self, metric: str) -> Optional[float]:
        """Mean subject-level std (subject variability)."""
        v = self.metric_subj_stds.get(metric)
        return v if v is not None and not math.isnan(v) else None

    def get_chance(self, metric: str) -> Optional[float]:
        if self.n_classes <= 0:
            return None
        return chance_value(metric, self.n_classes)


@dataclass
class ReportData:
    """All combinations ready for analysis or rendering."""
    benchmark_name: str
    metrics:        List[str]
    combinations:   List[CombinationMetrics]

    def datasets(self) -> List[str]:
        return sorted(set(c.dataset_name for c in self.combinations))

    def models(self) -> List[str]:
        return sorted(set(c.model_name for c in self.combinations))

    def get(self, dataset: str, model: str) -> Optional[CombinationMetrics]:
        for c in self.combinations:
            if c.dataset_name == dataset and c.model_name == model:
                return c
        return None

    def by_dataset(self, dataset: str) -> List[CombinationMetrics]:
        return [c for c in self.combinations if c.dataset_name == dataset]

    def n_classes_for(self, dataset: str) -> int:
        """Return n_classes for a dataset (from any successful combination)."""
        for c in self.by_dataset(dataset):
            if not c.failed and c.n_classes > 0:
                return c.n_classes
        return 0


# ── data loading ───────────────────────────────────────────────────────────────

def _extract_n_classes(predictions: Dict) -> int:
    """
    Count unique classes across all subjects' y_true lists.
    Returns 0 if predictions is empty or malformed.
    """
    all_labels = []
    for preds in predictions.values():
        all_labels.extend(preds.get('y_true', []))
    if not all_labels:
        return 0
    return int(len(set(all_labels)))


def load_from_cache(
    cache_dir: Path,
    metrics:   List[str],
    paradigm:  str = 'motor_imagery',
) -> ReportData:
    import numpy as np
    from collections import defaultdict

    cache_dir = cache_dir.resolve()
    if not cache_dir.is_dir():
        raise FileNotFoundError(f'Cache directory not found: {cache_dir}')

    json_files = [p for p in cache_dir.glob('*.json') if p.name != 'index.json']
    if not json_files:
        raise FileNotFoundError(
            f'No result files found in {cache_dir}.\n'
            f'Run the benchmark first to populate the cache.'
        )

    benchmark_name = cache_dir.parent.name

    # ── pass 1: collect one entry per (dataset, model, seed) ─────────────────

    # key -> list of per-seed dicts
    per_seed: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)

    for path in sorted(json_files):
        try:
            with open(path, encoding='utf-8') as f:
                payload = json.load(f)
        except Exception as e:
            print(f'  Warning: could not read {path.name}: {e}', file=sys.stderr)
            continue

        result     = payload.get('result', {})
        ds_name    = result.get('dataset_name', '?')
        model_name = result.get('model_name',   '?')
        eval_meth  = result.get('eval_method',  '')
        key        = (ds_name, model_name)

        if result.get('error'):
            per_seed[key].append({
                'eval_method': eval_meth,
                'failed':      True,
                'error':       result['error'],
            })
            continue

        inner               = result.get('result', {})
        per_subject_results = inner.get('per_subject_results', {})

        seed_metric_values: Dict[str, float] = {}
        seed_metric_stds:   Dict[str, float] = {}

        if per_subject_results:
            for metric in metrics:
                per_subj_scores: List[float] = []
                for subj_data in per_subject_results.values():
                    y_true = subj_data.get('y_true', [])
                    y_pred = subj_data.get('y_pred', [])
                    if not y_true or not y_pred:
                        continue
                    try:
                        per_subj_scores.append(compute_metric(y_true, y_pred, metric))
                    except Exception:
                        pass
                if per_subj_scores:
                    seed_metric_values[metric] = float(np.mean(per_subj_scores))
                    seed_metric_stds[metric]   = float(np.std(per_subj_scores))
        else:
            if 'accuracy' in metrics:
                if inner.get('accuracy_mean') is not None:
                    seed_metric_values['accuracy'] = float(inner['accuracy_mean'])
                    seed_metric_stds['accuracy']   = float(inner.get('accuracy_std', 0.0))
                else:
                    subj = inner.get('per_subject', {})
                    if subj:
                        scores = list(subj.values())
                        seed_metric_values['accuracy'] = float(np.mean(scores))
                        seed_metric_stds['accuracy']   = float(np.std(scores))

        n_classes = _extract_n_classes(per_subject_results) if per_subject_results else 0

        per_subj_acc: Dict[str, float] = {}
        for subj_id, subj_data in per_subject_results.items():
            acc = subj_data.get('accuracy')
            if acc is not None:
                per_subj_acc[str(subj_id)] = float(acc)
            elif subj_data.get('y_true') and subj_data.get('y_pred'):
                try:
                    per_subj_acc[str(subj_id)] = compute_metric(
                        subj_data['y_true'], subj_data['y_pred'], 'accuracy')
                except Exception:
                    pass

        global_seed = payload.get('global_seed')
        saved_at    = payload.get('saved_at', '')

        per_seed[key].append({
            'eval_method':        eval_meth,
            'failed':             False,
            'metric_values':      seed_metric_values,
            'metric_stds':        seed_metric_stds,
            'n_classes':          n_classes,
            'per_subject_scores': per_subj_acc,
            'global_seed':        global_seed,
            'saved_at':           saved_at,
        })

    # ── deduplication: when same seed appears more than once keep most recent ──
    for key in per_seed:
        seen: Dict[Any, Dict] = {}   # seed_value -> most-recent entry
        no_seed: List[Dict]   = []   # entries without a seed number
        for entry in per_seed[key]:
            s = entry.get('global_seed')
            if s is None:
                no_seed.append(entry)
            elif s not in seen or entry.get('saved_at', '') > seen[s].get('saved_at', ''):
                seen[s] = entry
        per_seed[key] = list(seen.values()) + no_seed

    # ── pass 2: aggregate across seeds ────────────────────────────────────────

    combinations: List[CombinationMetrics] = []

    for (ds_name, model_name), seed_entries in per_seed.items():
        eval_meth = seed_entries[0]['eval_method']
        ok_seeds  = [s for s in seed_entries if not s['failed']]

        if not ok_seeds:
            combinations.append(CombinationMetrics(
                dataset_name=  ds_name,
                model_name=    model_name,
                eval_method=   eval_meth,
                metric_values= {},
                metric_stds=   {},
                status=        'ERROR',
                error=         seed_entries[0].get('error', 'unknown'),
            ))
            continue

        agg_values:    Dict[str, float] = {}
        agg_seed_stds: Dict[str, float] = {}
        agg_subj_stds: Dict[str, float] = {}
        n_classes = max(s.get('n_classes', 0) for s in ok_seeds)

        for metric in metrics:
            seed_means = [
                s['metric_values'][metric]
                for s in ok_seeds
                if metric in s.get('metric_values', {})
            ]
            seed_subj_stds = [
                s['metric_stds'][metric]
                for s in ok_seeds
                if metric in s.get('metric_stds', {})
            ]
            if seed_means:
                agg_values[metric]    = float(np.mean(seed_means))
                agg_seed_stds[metric] = float(np.std(seed_means))
            if seed_subj_stds:
                agg_subj_stds[metric] = float(np.mean(seed_subj_stds))

        all_subj_seeds: Dict[str, List[float]] = {}
        for s in ok_seeds:
            for sid, score in s.get('per_subject_scores', {}).items():
                all_subj_seeds.setdefault(sid, []).append(score)
        agg_per_subj = {sid: float(np.mean(scores)) for sid, scores in all_subj_seeds.items()}

        combinations.append(CombinationMetrics(
            dataset_name=      ds_name,
            model_name=        model_name,
            eval_method=       eval_meth,
            metric_values=     agg_values,
            metric_stds=       agg_seed_stds,
            metric_subj_stds=  agg_subj_stds,
            per_subject_scores=agg_per_subj,
            n_seeds=           len(ok_seeds),
            n_classes=         n_classes,
        ))

    return ReportData(
        benchmark_name= benchmark_name,
        metrics=        metrics,
        combinations=   combinations,
    )


def load_from_csv(csv_path: Path, metrics: List[str]) -> ReportData:
    """
    Load from a summary CSV (accuracy only - no predictions available).
    n_classes is unknown from CSV, so chance level will not be shown.
    """
    import csv as csv_module

    non_acc = [m for m in metrics if m != 'accuracy']
    if non_acc:
        print(
            f'Warning: metrics {non_acc} require predictions from the cache.\n'
            f'  Only "accuracy" is available from a CSV. Use --cache instead.',
            file=sys.stderr,
        )
    active_metrics = [m for m in metrics if m == 'accuracy']

    combinations: List[CombinationMetrics] = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv_module.DictReader(f)
        for row in reader:
            mean   = _float_or_nan(row.get('accuracy_mean', ''))
            std    = _float_or_nan(row.get('accuracy_std', ''))
            status = row.get('status', 'OK')
            combinations.append(CombinationMetrics(
                dataset_name=  row.get('dataset', ''),
                model_name=    row.get('model', ''),
                eval_method=   row.get('eval_method', ''),
                metric_values= {'accuracy': mean} if status == 'OK' else {},
                metric_stds=   {'accuracy': std}  if status == 'OK' else {},
                n_classes=     0,   # unknown from CSV
                status=        status,
                error=         row.get('error', ''),
            ))

    stem = csv_path.stem.removeprefix('summary_')
    return ReportData(
        benchmark_name= stem,
        metrics=        active_metrics or ['accuracy'],
        combinations=   combinations,
    )


def _float_or_nan(s: str) -> float:
    try:
        v = float(s)
        return v if not math.isnan(v) else float('nan')
    except (ValueError, TypeError):
        return float('nan')


# ── subject consistency analysis ───────────────────────────────────────────────

def _mean_pairwise_spearman(pivot) -> Optional[float]:
    """Mean of the off-diagonal upper triangle of a model x model Spearman
    correlation matrix computed from a subjects x models value table
    (pandas DataFrame). Ties and missing subject/model cells are handled
    via pandas' own rank-based, pairwise-complete correlation."""
    import numpy as np

    corr = pivot.corr(method='spearman').to_numpy()
    n = corr.shape[0]
    if n < 2:
        return None
    iu = np.triu_indices(n, k=1)
    vals = corr[iu]
    vals = vals[~np.isnan(vals)]
    return float(np.mean(vals)) if len(vals) else None


def compute_subject_consistency(
    data: ReportData,
    bad_pct: float = 0.25,
    n_bootstrap: int = 1000,
    random_state: int = 0,
) -> List[Dict]:
    """
    For each dataset, compute cross-model Spearman rank correlation of per-subject
    accuracy and identify subjects that are consistently below the bad_pct quantile.

    Also reports a bootstrap 95% CI (resampling subjects with replacement,
    n_bootstrap iterations) for the mean pairwise Spearman correlation: with
    few subjects (e.g. n=9), the point estimate alone is imprecise and
    datasets should not be compared as if their correlations were equally
    reliable - the CI width makes that imprecision explicit instead of
    hiding it in a single number.

    Returns list of dicts, one per dataset that has per-subject data from >= 2 models.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(random_state)

    results = []
    for ds in data.datasets():
        combos = [c for c in data.by_dataset(ds) if not c.failed and c.per_subject_scores]
        if len(combos) < 2:
            continue
        all_subjects = sorted(set(sid for c in combos for sid in c.per_subject_scores))
        if len(all_subjects) < 3:
            continue

        mat = {
            sid: {c.model_name: c.per_subject_scores.get(sid) for c in combos}
            for sid in all_subjects
        }

        mean_per_subj: Dict[str, float] = {}
        std_per_subj:  Dict[str, float] = {}
        for sid in all_subjects:
            scores = [v for v in mat[sid].values() if v is not None]
            if scores:
                mean_per_subj[sid] = float(np.mean(scores))
                # ddof=1: sample std across models - undefined (NaN omitted) for a
                # single-model subject, since "variability across models" needs >=2.
                std_per_subj[sid] = float(np.std(scores, ddof=1)) if len(scores) > 1 else float('nan')

        if not mean_per_subj:
            continue

        threshold = float(np.quantile(list(mean_per_subj.values()), bad_pct))
        consistently_bad = [
            sid for sid in all_subjects
            if sid in mean_per_subj
            and mean_per_subj[sid] <= threshold
            and all((v is None or v <= threshold) for v in mat[sid].values())
        ]

        pivot = pd.DataFrame(
            {c.model_name: [c.per_subject_scores.get(sid) for sid in all_subjects] for c in combos},
            index=all_subjects,
        )
        mean_spearman = _mean_pairwise_spearman(pivot)

        # bootstrap 95% CI over subjects (case resampling)
        ci_low = ci_high = boot_sd = None
        if mean_spearman is not None:
            n_subj = len(all_subjects)
            boot_means = []
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n_subj, size=n_subj)
                boot_pivot = pivot.iloc[idx]
                m = _mean_pairwise_spearman(boot_pivot)
                if m is not None and not math.isnan(m):
                    boot_means.append(m)
            if len(boot_means) >= max(50, n_bootstrap // 4):
                ci_low  = float(np.percentile(boot_means, 2.5))
                ci_high = float(np.percentile(boot_means, 97.5))
                # ddof=1: sample std of the bootstrap distribution - the
                # per-dataset variance fed into pool_subject_consistency's
                # inverse-variance weighting.
                boot_sd = float(np.std(boot_means, ddof=1))

        results.append({
            'dataset':          ds,
            'models':           [c.model_name for c in combos],
            'subjects':         all_subjects,
            'matrix':           mat,
            'mean_per_subject': mean_per_subj,
            'std_per_subject':  std_per_subj,
            'consistently_bad': consistently_bad,
            'mean_spearman':    mean_spearman,
            'spearman_ci_low':  ci_low,
            'spearman_ci_high': ci_high,
            'spearman_boot_sd': boot_sd,
            'n_bootstrap':      n_bootstrap,
            'n_subjects':       len(all_subjects),
            'n_models':         len(combos),
            'threshold':        threshold,
        })

    return results


def pool_subject_consistency(results: List[Dict]) -> Optional[Dict]:
    """
    Random-effects (DerSimonian-Laird) meta-analytic pooling of the per-dataset
    mean pairwise Spearman correlations returned by compute_subject_consistency,
    weighted by the inverse of each dataset's own bootstrap variance.

    Unlike a fixed-effect pool (which assumes one true rho shared by every
    dataset and understates the combined uncertainty when datasets actually
    disagree), random effects adds a between-dataset variance component
    (tau^2) on top of each dataset's own sampling variance, and reports I^2
    (0-100%): the fraction of total variation across datasets that reflects
    genuine between-dataset heterogeneity rather than per-dataset sampling
    noise. A high I^2 here is itself informative for RQ1 - it means "how
    consistent subject-specific performance is" differs by dataset, not just
    by sampling error.

    Returns None if fewer than 2 datasets have a usable (rho, variance) pair.
    """
    import numpy as np

    usable = [r for r in results if r.get('mean_spearman') is not None and r.get('spearman_boot_sd')]
    if len(usable) < 2:
        return None

    rhos  = np.array([r['mean_spearman']    for r in usable])
    variances = np.array([r['spearman_boot_sd'] ** 2 for r in usable])
    variances = np.maximum(variances, 1e-12)   # guard against a degenerate zero-variance dataset

    w_fe = 1.0 / variances
    rho_fe = float(np.sum(w_fe * rhos) / np.sum(w_fe))

    k  = len(usable)
    df = k - 1
    q  = float(np.sum(w_fe * (rhos - rho_fe) ** 2))
    c  = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0

    w_re = 1.0 / (variances + tau2)
    rho_re = float(np.sum(w_re * rhos) / np.sum(w_re))
    var_re = float(1.0 / np.sum(w_re))
    se_re  = float(np.sqrt(var_re))

    i2 = max(0.0, (q - df) / q * 100) if q > 0 else 0.0

    return {
        'k':          k,
        'datasets':   [r['dataset'] for r in usable],
        'rho_pooled': rho_re,
        'ci_low':     rho_re - 1.96 * se_re,
        'ci_high':    rho_re + 1.96 * se_re,
        'se':         se_re,
        'tau2':       tau2,
        'q':          q,
        'df':         df,
        'i2':         i2,
    }
