# src/benchmark/parallel_config.py
"""
ParallelConfig — opt-in configurable parallelism for BenchmarkRunner.

When BenchmarkConfig.parallel is None (the default), the runner behaves
exactly as before: one combination at a time, fully sequential.

When present, the runner splits each dataset's (model, seed) combinations
into two independent pools that run concurrently:
  - GPU pool: one NN model per GPU (resource_kind == GPU), size = len(gpu_ids)
  - CPU pool: classical encoder+classifier models (resource_kind == CPU),
    size = cpu_workers (conservative default of 1, since RAM headroom for
    running multiple GridSearchCV jobs at once isn't reliably knowable)

ResourceKind is intentionally kept out of the models: it is scheduling
metadata, declared by each ModelEntry (YAML 'resource:', default cpu).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class ResourceKind(str, Enum):
    """Which kind of compute resource a model's evaluation is bound by."""
    CPU = 'cpu'
    GPU = 'gpu'


@dataclass
class ParallelConfig:
    """
    Parameters
    ----------
    gpu_ids : List[int]
        GPUs available to the GPU pool. Empty list (default) means
        auto-detect via torch.cuda.device_count(). One NN combination runs
        per GPU at a time, so the GPU pool size is always len(gpu_ids).
    cpu_workers : int
        Classical (CPU-bound) combinations run concurrently, this many at a
        time. Default 1: classical models already use all cores internally
        (GridSearchCV n_jobs=-1), and RAM headroom for running several at
        once isn't auto-derivable, so this is a manual tuning knob.
    """
    gpu_ids:     List[int] = field(default_factory=list)
    cpu_workers: int = 1

    def resolved_gpu_ids(self) -> List[int]:
        """GPU ids to use, auto-detecting via torch if none were configured."""
        if self.gpu_ids:
            return self.gpu_ids
        import torch
        return list(range(torch.cuda.device_count()))
