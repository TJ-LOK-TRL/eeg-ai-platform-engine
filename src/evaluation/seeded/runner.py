# src/evaluation/seeded/runner.py
"""
SeededRunner — generic multi-seed evaluation harness with atomic per-run caching.

Designed to be dataset- and model-agnostic. The caller provides two callables:
  - build_model_fn(params, seed) -> IModel
  - evaluate_fn(model, X, y, subject_ids, seed) -> EvaluationResult

After each completed (config, seed) run the result is written atomically to
disk and the summary CSVs are regenerated — so the study state on disk is
always consistent even if the process is interrupted.

Storage layout:
  results/seeded/{study_name}/
    cache/            <- one .json per completed (config, seed) run
    seed.csv          <- one row per (config, seed); regenerated after every run
    config.csv        <- one row per config with aggregated stats
    config.md         <- markdown summary
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.evaluation.results import EvaluationResult
from src.evaluation.seeded.cache import SeededRunCache
from src.evaluation.seeded.records import ConfigSummary, RunRecord
from src.models.core import IModel


class SeededRunner:
    """
    Runs model configurations over multiple seeds with atomic per-run caching.

    Parameters
    ----------
    study_name : str
        Determines the output directory: results/seeded/{study_name}/
    seeds : List[int]
        Random seeds to evaluate for each configuration.
    n_jobs : int
        Parallelism across seeds within a config. 1 = sequential (recommended
        for long runs — avoids interleaved stdout and cache write contention).
    verbose : bool
        Print progress to stdout during execution.
    results_root : str
        Root directory for all seeded study outputs.
    """

    RESULTS_ROOT: str = 'results/seeded'

    def __init__(
        self,
        study_name:   str,
        seeds:        List[int],
        n_jobs:       int  = 1,
        verbose:      bool = True,
        results_root: str  = RESULTS_ROOT,
    ) -> None:
        self.study_name:  str       = study_name
        self.seeds:       List[int] = seeds
        self.n_jobs:      int       = n_jobs
        self.verbose:     bool      = verbose
        self.output_dir:  Path      = Path(results_root) / study_name

        self._cache:     SeededRunCache            = SeededRunCache(self.output_dir / 'cache')
        self._records:   List[RunRecord]           = []
        self._summaries: Dict[str, ConfigSummary]  = {}

    # ── execution ─────────────────────────────────────────────────────────────

    def run(
        self,
        configs:        List[Tuple[str, Dict[str, Any]]],
        build_model_fn: Callable[[Dict[str, Any], int], IModel],
        evaluate_fn:    Callable[[IModel, np.ndarray, np.ndarray, np.ndarray, int], EvaluationResult],
        X:              np.ndarray,
        y:              np.ndarray,
        subject_ids:    np.ndarray,
    ) -> SeededRunner:
        """
        Run all configs x seeds, skipping any (config, seed) already cached.

        To exclude subjects, filter the arrays before calling run():
            mask = ~np.isin(subject_ids, [5, 8])
            runner.run(..., X=X[mask], y=y[mask], subject_ids=subject_ids[mask])
        """
        self._restore_from_cache(configs)

        for label, params in configs:
            done_seeds: List[int] = [r.seed for r in self._records if r.config_label == label]
            remaining:  List[int] = [s for s in self.seeds if s not in done_seeds]

            if self.verbose:
                print(
                    f'\n[SeededRunner] Config: {label}'
                    f'  ({len(done_seeds)}/{len(self.seeds)} seeds cached,'
                    f' {len(remaining)} to run)',
                    flush=True,
                )

            if self.n_jobs == 1:
                for seed in self.seeds:
                    if self._cache.is_record_done(label, seed):
                        if self.verbose:
                            cached = next(r for r in self._records if r.config_label == label and r.seed == seed)
                            print(f'  seed={seed:>4}  [cached]  mean={cached.mean:.3f}', flush=True)
                        continue

                    record = self._run_one(label, params, seed, build_model_fn, evaluate_fn, X, y, subject_ids)
                    self._cache.save_record(record)          # atomic — survives crash immediately after
                    self._records.append(record)
                    self._summaries[label].records.append(record)
                    self._flush_csvs()                       # CSVs always reflect current state

                    if self.verbose:
                        print(
                            f'  seed={seed:>4}  mean={record.mean:.3f}'
                            f'  std={record.std:.3f}  [{record.elapsed_seconds:.1f}s]',
                            flush=True,
                        )
            else:
                # parallel: atomic file writes are process-safe (distinct paths per worker);
                # CSV flush happens after all remaining seeds for this config complete.
                if remaining:
                    from joblib import Parallel, delayed
                    new_records: List[RunRecord] = Parallel(n_jobs=self.n_jobs, prefer='processes')(
                        delayed(self._run_one)(label, params, seed, build_model_fn, evaluate_fn, X, y, subject_ids)
                        for seed in remaining
                    )
                    for record in new_records:
                        self._cache.save_record(record)
                        
                        self._records.append(record)
                        self._summaries[label].records.append(record)
                    self._flush_csvs()

            if self.verbose and self._summaries[label].records:
                s = self._summaries[label]
                print(
                    f'  --> {label}: {s.mean:.3f} +/- {s.std:.3f}'
                    f'  (min={s.min:.3f} max={s.max:.3f})',
                    flush=True,
                )

        return self

    def _restore_from_cache(self, configs: List[Tuple[str, Dict[str, Any]]]) -> None:
        """
        Load cached records for the requested configs into memory at startup.
        Records for configs not in the current run are ignored but not deleted.
        """
        requested: Dict[str, Dict[str, Any]] = {label: params for label, params in configs}

        for label, params in configs:
            if label not in self._summaries:
                self._summaries[label] = ConfigSummary(config_label=label, config_params=params)

        restored = 0
        for record in self._cache.load_all():
            if record.config_label not in requested:
                continue
            self._records.append(record)
            self._summaries[record.config_label].records.append(record)
            restored += 1

        if restored and self.verbose:
            print(f'[SeededRunner] Restored {restored} cached run(s).', flush=True)

    def _run_one(
        self,
        label:          str,
        params:         Dict[str, Any],
        seed:           int,
        build_model_fn: Callable[[Dict[str, Any], int], IModel],
        evaluate_fn:    Callable[[IModel, np.ndarray, np.ndarray, np.ndarray, int], EvaluationResult],
        X:              np.ndarray,
        y:              np.ndarray,
        subject_ids:    np.ndarray,
    ) -> RunRecord:
        t0     = time.perf_counter()
        model  = build_model_fn(params, seed)
        result = evaluate_fn(model, X, y, subject_ids, seed)
        return RunRecord(
            config_label=    label,
            config_params=   params,
            seed=            seed,
            subject_scores=  dict(result.per_subject),
            subject_preds=   {s: r.y_pred for s, r in result.per_subject_results.items()},
            subject_trues=   {s: r.y_true for s, r in result.per_subject_results.items()},
            elapsed_seconds= time.perf_counter() - t0,
        )

    # ── output ────────────────────────────────────────────────────────────────

    def _flush_csvs(self) -> None:
        """Regenerate seed.csv and config.csv from current in-memory state."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for level in ('seed', 'config'):
            df = self.to_dataframe(level)
            if not df.empty:
                df.to_csv(self.output_dir / f'{level}.csv', index=False)

    def to_dataframe(self, level: str = 'seed') -> pd.DataFrame:
        """
        Build a DataFrame from in-memory results.

        Parameters
        ----------
        level : 'seed' | 'config'
            'seed'   -> one row per (config, seed) with per-subject columns S01..SNN
            'config' -> one row per config with mean/std/min/max + per-subject stats
        """
        if not self._records:
            return pd.DataFrame()

        if level == 'seed':
            rows: List[Dict[str, Any]] = []
            for r in self._records:
                row: Dict[str, Any] = {
                    'config': r.config_label,
                    'seed':   r.seed,
                    'mean':   round(r.mean, 4),
                    'std':    round(r.std,  4),
                }
                for s, acc in sorted(r.subject_scores.items()):
                    row[f'S{s:02d}'] = round(acc, 4)
                rows.append(row)
            return pd.DataFrame(rows)

        if level == 'config':
            config_rows: List[Dict[str, Any]] = []
            for label, summary in self._summaries.items():
                if not summary.records:
                    continue
                row: Dict[str, Any] = {
                    'config':  label,
                    'mean':    round(summary.mean, 4),
                    'std':     round(summary.std,  4),
                    'min':     round(summary.min,  4),
                    'max':     round(summary.max,  4),
                    'n_seeds': len(summary.records),
                }
                for s, stats in summary.subject_stats().items():
                    row[f'S{s:02d}_mean'] = round(stats['mean'], 4)
                    row[f'S{s:02d}_std']  = round(stats['std'],  4)
                config_rows.append(row)
            return (
                pd.DataFrame(config_rows)
                .sort_values('mean', ascending=False)
                .reset_index(drop=True)
            )

        raise ValueError(f"level must be 'seed' or 'config', got '{level}'")

    def save_all(self) -> None:
        """Flush CSVs and write the Markdown summary. Safe to call at any point."""
        self._flush_csvs()
        self.to_markdown()

    def to_markdown(self, level: str = 'config') -> Path:
        """Write a Markdown summary table and return the file path."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f'{level}.md'
        path.write_text(
            self.to_dataframe(level).to_markdown(index=False) or '',
            encoding='utf-8',
        )
        if self.verbose:
            print(f'[SeededRunner] Saved: {path}')
        return path

    def print_summary(self, sort_by: str = 'mean') -> None:
        """Print a ranked summary table followed by per-subject stats per config."""
        df = self.to_dataframe('config')
        if df.empty:
            print('[SeededRunner] No results yet.')
            return

        print(f'\n{"="*60}')
        print(f'STUDY: {self.study_name}  |  sorted by {sort_by}')
        print('='*60)
        summary_cols = [c for c in ('config', 'mean', 'std', 'min', 'max', 'n_seeds') if c in df.columns]
        print(df.sort_values(sort_by, ascending=False)[summary_cols].to_string(index=False))

        for label, summary in self._summaries.items():
            stats = summary.subject_stats()
            if not stats:
                continue
            print(f'\n  {label}:')
            for s, st in sorted(stats.items()):
                flag = '  <-- consistently weak' if st['mean'] < 0.35 else ''
                print(
                    f'    S{s:02d}: mean={st["mean"]:.3f}  std={st["std"]:.3f}'
                    f'  [{st["min"]:.3f}--{st["max"]:.3f}]{flag}'
                )
        print()