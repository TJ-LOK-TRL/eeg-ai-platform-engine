# src/evaluation/seeded/cache.py
"""
SeededRunCache - LabeledCache configured for RunRecord objects.

A thin domain adapter: binds LabeledCache[RunRecord] to the concrete
deserialisation function so callers never need to pass from_dict explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from src.cache.labeled import LabeledCache
from src.evaluation.seeded.records import RunRecord


class SeededRunCache(LabeledCache[RunRecord]):
    """
    Crash-safe per-run cache for SeededRunner.

    Storage layout (all files inside *cache_dir*)::

        {config_label}__seed{seed:03d}.json   <- completed run
        {config_label}__seed{seed:03d}.tmp    <- in-progress; removed on startup

    Parameters
    ----------
    cache_dir : Path
        Directory where cache files are stored. Created if it does not exist.
    """

    def __init__(self, cache_dir: Path) -> None:
        super().__init__(cache_dir=cache_dir, from_dict=RunRecord.from_dict)

    def load_all_records(self) -> List[RunRecord]:
        """Alias for load_all() with explicit name for use in SeededRunner."""
        return self.load_all()

    def save_record(self, record: RunRecord) -> None:
        """Save a RunRecord using config_label as label and record.seed as seed."""
        self.save(label=record.config_label, seed=record.seed, item=record)

    def is_record_done(self, config_label: str, seed: int) -> bool:
        """Check if a (config_label, seed) pair has been completed."""
        return self.is_done(label=config_label, seed=seed)