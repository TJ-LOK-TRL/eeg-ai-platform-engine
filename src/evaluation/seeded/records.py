# src/evaluation/seeded/records.py
"""
Data classes for seeded evaluation results.

RunRecord     — result for a single (config, seed) pair.
ConfigSummary — aggregation of all seed records for one configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np


@dataclass
class RunRecord:
    """Result for one config x one seed: per-subject accuracies + timing."""

    config_label:    str
    config_params:   Dict[str, Any]
    seed:            int
    subject_scores:  Dict[int, float]   # {subject_id: accuracy}
    subject_preds:   Dict[int, List]  = field(default_factory=dict)  # {subj: y_pred}
    subject_trues:   Dict[int, List]  = field(default_factory=dict)  # {subj: y_true}
    elapsed_seconds: float = 0.0
    extras:          Dict[str, Any] = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return float(np.mean(list(self.subject_scores.values())))

    @property
    def std(self) -> float:
        return float(np.std(list(self.subject_scores.values())))

    @property
    def subjects(self) -> List[int]:
        return sorted(self.subject_scores.keys())

    def to_dict(self) -> Dict[str, Any]:
        return {
            'config_label':    self.config_label,
            'config_params':   self.config_params,
            'seed':            self.seed,
            # JSON keys must be strings
            'subject_scores':  {str(k): v for k, v in self.subject_scores.items()},
            'elapsed_seconds': self.elapsed_seconds,
            'subject_preds': {str(k): v for k, v in self.subject_preds.items()},
            'subject_trues': {str(k): v for k, v in self.subject_trues.items()},
            'extras': self.extras,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> RunRecord:
        return RunRecord(
            config_label=    d['config_label'],
            config_params=   d['config_params'],
            seed=            d['seed'],
            subject_scores=  {int(k): v for k, v in d['subject_scores'].items()},
            elapsed_seconds= d.get('elapsed_seconds', 0.0),
            subject_preds= {int(k): v for k, v in d.get('subject_preds', {}).items()},
            subject_trues= {int(k): v for k, v in d.get('subject_trues', {}).items()},
            extras= d.get('extras', {}),
        )


@dataclass
class ConfigSummary:
    """Aggregates all seed RunRecords for a single configuration."""

    config_label:  str
    config_params: Dict[str, Any]
    records:       List[RunRecord] = field(default_factory=list)

    @property
    def seed_means(self) -> List[float]:
        return [r.mean for r in self.records]

    @property
    def mean(self) -> float:
        return float(np.mean(self.seed_means))

    @property
    def std(self) -> float:
        return float(np.std(self.seed_means))

    @property
    def min(self) -> float:
        return float(np.min(self.seed_means))

    @property
    def max(self) -> float:
        return float(np.max(self.seed_means))

    def subject_stats(self) -> Dict[int, Dict[str, float]]:
        """Per-subject mean/std/min/max across all seeds."""
        if not self.records:
            return {}
        return {
            s: {
                'mean': float(np.mean([r.subject_scores[s] for r in self.records if s in r.subject_scores])),
                'std':  float(np.std( [r.subject_scores[s] for r in self.records if s in r.subject_scores])),
                'min':  float(np.min( [r.subject_scores[s] for r in self.records if s in r.subject_scores])),
                'max':  float(np.max( [r.subject_scores[s] for r in self.records if s in r.subject_scores])),
            }
            for s in self.records[0].subjects
        }