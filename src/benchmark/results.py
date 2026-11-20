# src/benchmark/results.py
"""
Benchmark result types.

CombinationResult — result of a single (model x dataset) combination.
                    Wraps EvaluationResult and adds benchmark metadata
                    (dataset_name, model_name, eval_method, error).

BenchmarkResult   — aggregates all CombinationResults from an NxM run.
                    Provides display, filtering, and metrics recomputation.

Design note:
    CombinationResult does not duplicate EvaluationResult fields — it holds
    an EvaluationResult instance and exposes its data via properties.
    This means to_dict / from_dict delegate to EvaluationResult, and any
    new field added to EvaluationResult is automatically available here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.evaluation.results import EvaluationResult


@dataclass
class CombinationResult:
    """
    Result of a single (model x dataset x seed) combination.

    Wraps EvaluationResult with benchmark-level metadata: which dataset,
    which model, which eval protocol, which seed, and whether it failed.

    Implements the Cacheable protocol (to_dict / from_dict) so it can be
    stored in BenchmarkCache / ContentAddressedCache.
    """

    dataset_name: str
    model_name:   str
    eval_method:  str
    result:       EvaluationResult
    error:        Optional[str] = None
    seed:         int           = 0

    # ── convenience properties ─────────────────────────────────────────────────

    @property
    def failed(self) -> bool:
        return self.error is not None

    @property
    def accuracy_mean(self) -> float:
        return self.result.accuracy_mean

    @property
    def accuracy_std(self) -> float:
        return self.result.accuracy_std

    @property
    def per_subject(self) -> Dict[int, float]:
        return self.result.per_subject

    @property
    def has_predictions(self) -> bool:
        return bool(self.result.per_subject_results)

    # ── metrics ───────────────────────────────────────────────────────────────

    def compute_metrics(self, paradigm: str = 'motor_imagery') -> Optional[Dict]:
        """Compute full metrics across all subjects combined."""
        if not self.has_predictions:
            return None
        return self.result.compute_all_metrics(paradigm=paradigm)

    def compute_per_subject_metrics(self, paradigm: str = 'motor_imagery') -> Dict[int, Dict]:
        """Compute metrics individually per subject."""
        if not self.has_predictions:
            return {}
        return self.result.per_subject_metrics(paradigm=paradigm)

    # ── serialisation ─────────────────────────────────────────────────────────

    def to_dict(self) -> Dict:
        return {
            'dataset_name': self.dataset_name,
            'model_name':   self.model_name,
            'eval_method':  self.eval_method,
            'result':       self.result.to_dict(),
            'error':        self.error,
            'seed':         self.seed,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> CombinationResult:
        return cls(
            dataset_name= d['dataset_name'],
            model_name=   d['model_name'],
            eval_method=  d['eval_method'],
            result=       EvaluationResult.from_dict(d['result']),
            error=        d.get('error'),
            seed=         d.get('seed', 0),
        )

    # ── reporting ─────────────────────────────────────────────────────────────

    def to_row(self) -> Dict:
        """Flat dict for CSV summary — one row per combination."""
        return {
            'dataset':         self.dataset_name,
            'model':           self.model_name,
            'accuracy_mean':   round(self.accuracy_mean, 4) if not self.failed else float('nan'),
            'accuracy_std':    round(self.accuracy_std,  4) if not self.failed else float('nan'),
            'eval_method':     self.eval_method,
            'has_predictions': self.has_predictions,
            'status':          'ERROR' if self.failed else 'OK',
            'error':           self.error or '',
        }

@dataclass
class BenchmarkResult:
    """Collection of all CombinationResults from an NxM benchmark run."""

    benchmark_name: str
    combinations:   List[CombinationResult] = field(default_factory=list)

    def add(self, result: CombinationResult) -> None:
        self.combinations.append(result)

    # ── views ─────────────────────────────────────────────────────────────────

    def datasets(self) -> List[str]:
        return sorted({c.dataset_name for c in self.combinations})

    def models(self) -> List[str]:
        return sorted({c.model_name for c in self.combinations})

    def by_dataset(self, dataset_name: str) -> List[CombinationResult]:
        return [c for c in self.combinations if c.dataset_name == dataset_name]

    def by_model(self, model_name: str) -> List[CombinationResult]:
        return [c for c in self.combinations if c.model_name == model_name]

    def get_all(self, dataset_name: str, model_name: str) -> List[CombinationResult]:
        """All results for a (dataset, model) pair across seeds."""
        return [
            c for c in self.combinations
            if c.dataset_name == dataset_name and c.model_name == model_name
        ]

    def get(self, dataset_name: str, model_name: str) -> Optional[CombinationResult]:
        """First result for a (dataset, model) pair. Use get_all() for multi-seed."""
        results = self.get_all(dataset_name, model_name)
        return results[0] if results else None

    def successful(self) -> List[CombinationResult]:
        return [c for c in self.combinations if not c.failed]

    def failed(self) -> List[CombinationResult]:
        return [c for c in self.combinations if c.failed]

    # ── accuracy table ────────────────────────────────────────────────────────

    def accuracy_table(self) -> Dict[str, Dict[str, str]]:
        """Returns {dataset: {model: formatted string}} aggregated across seeds."""
        table: Dict[str, Dict[str, str]] = {}
        for ds in self.datasets():
            table[ds] = {}
            for m in self.models():
                all_r = self.get_all(ds, m)
                if not all_r:
                    table[ds][m] = '-'
                elif all(r.failed for r in all_r):
                    table[ds][m] = 'ERROR'
                else:
                    table[ds][m] = self._fmt_accuracy(ds, m)
        return table

    # ── metrics recomputation ─────────────────────────────────────────────────

    def recompute_metrics(self, paradigm: str = 'motor_imagery') -> Dict[str, Dict]:
        """
        Recompute full metrics for all successful combinations from stored predictions.
        Returns {'{dataset}/{model}': metrics_dict}.
        Combinations without saved predictions are skipped.
        """
        return {
            f'{c.dataset_name}/{c.model_name}': metrics
            for c in self.successful()
            if c.has_predictions
            and (metrics := c.compute_metrics(paradigm=paradigm)) is not None
        }

    # ── summary ───────────────────────────────────────────────────────────────

    def _seed_mean(self, dataset_name: str, model_name: str) -> float:
        """Mean of accuracy_mean values across successful seeds."""
        ok = [r for r in self.get_all(dataset_name, model_name) if not r.failed]
        if not ok:
            return float('-inf')
        return float(np.mean([r.accuracy_mean for r in ok]))

    def _fmt_accuracy(self, dataset_name: str, model_name: str) -> str:
        ok = [r for r in self.get_all(dataset_name, model_name) if not r.failed]
        if not ok:
            return 'ERROR'
        means     = [r.accuracy_mean for r in ok]
        subj_std  = float(np.mean([r.accuracy_std for r in ok]))
        if len(ok) == 1:
            return f'{means[0]:.3f} ± 0.000 [subj: ±{subj_std:.3f}]'
        seed_std = float(np.std(means))
        return (
            f'{np.mean(means):.3f} ± {seed_std:.3f} ({len(ok)} seeds)'
            f' [subj: ±{subj_std:.3f}]'
        )

    def summary_lines(self) -> List[str]:
        ok  = self.successful()
        err = self.failed()
        n_seeds = len({c.seed for c in self.combinations})

        lines = [
            f'=== Benchmark: {self.benchmark_name} ===',
            f'Total: {len(self.combinations)} runs | OK: {len(ok)} | Errors: {len(err)}'
            + (f' | Seeds: {n_seeds}' if n_seeds > 1 else ''),
        ]

        if ok:
            best_ds, best_m = max(
                ((ds, m) for ds in self.datasets() for m in self.models()
                 if self.get_all(ds, m) and any(not r.failed for r in self.get_all(ds, m))),
                key=lambda dm: self._seed_mean(*dm),
            )
            lines.append(f'Best: {best_m} on {best_ds} - {self._fmt_accuracy(best_ds, best_m)}')

        for ds in self.datasets():
            lines.append(f'\n-- {ds} --')
            model_names = sorted(
                self.models(),
                key=lambda m: -self._seed_mean(ds, m),
            )
            for m in model_names:
                all_r = self.get_all(ds, m)
                if not all_r:
                    continue
                if all(r.failed for r in all_r):
                    lines.append(f'  {m:<40} ERROR: {all_r[0].error}')
                else:
                    lines.append(f'  {m:<40} {self._fmt_accuracy(ds, m)}')

        return lines

    def print_summary(self) -> None:
        print('\n'.join(self.summary_lines()))