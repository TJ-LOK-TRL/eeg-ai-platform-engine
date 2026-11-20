# src/datasets/yaml/loader.py
"""
DatasetYamlLoader: builds BaseDataset instances from a YAML config.

Single dataset:
    dataset:
      BCICompIV2a:
        subjects: [1, 2, 3]
        tmin: 0
        tmax: 4

Multiple datasets (parse supported; merging handled by the caller):
    dataset:
      - BCICompIV2a: {subjects: [1, 2, 3]}
      - BCICompIV2b: {subjects: [1, 2]}

Two steps:
    interpret(): checks the section without reading any data, collects
                 every issue, returns the specs.
    build():     interpret(), raise if there are errors, then ObjectBuilder.

interpret() also instantiates each valid entry, so the dataset's own
constructor checks run too: dataset constructors never read data (checked by
tests/datasets/test_dataset_contract.py). That instance is kept in the
DatasetPlan: build() returns it, and its specs (known without data) let
callers check model shapes before any data is loaded.

Usage:
    result = DatasetYamlLoader.build('configs/datasets/bci.yaml')
    # result is BaseDataset (single) or List[BaseDataset] (multiple)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

from src.datasets.core.base_dataset import BaseDataset
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from src.registry.object_checker import (
    IssueCollector,
    ObjectChecker,
    is_class_spec,
    join_path,
    spec_shape,
)
from src.utils.io import load_yaml


@dataclass
class DatasetPlan:
    """One dataset entry as interpreted: the entry as written and, when it has no
    problems, the dataset built while checking it (constructors read no data)."""
    entry:   Any
    dataset: Optional[BaseDataset] = None


class DatasetYamlLoader:

    @classmethod
    def build(
        cls,
        path_or_dict: Union[str, Path, dict],
    ) -> Union[BaseDataset, List[BaseDataset]]:
        """
        Build one or more BaseDataset instances from a YAML file or dict.

        Returns BaseDataset for the single-entry format,
        List[BaseDataset] for the list format.
        Raises ConfigValidationError listing every problem if the YAML is invalid.
        """
        AutoDiscoveryRegistry.discover()
        raw    = load_yaml(path_or_dict, 'Dataset YAML')
        issues = IssueCollector()
        if not isinstance(raw, dict) or 'dataset' not in raw:
            issues.error('dataset', 'missing_section', "Missing 'dataset' section.")
            plans: List[DatasetPlan] = []
        else:
            plans = cls.interpret(raw['dataset'], issues)
        issues.report().raise_if_errors('Invalid dataset YAML')

        if isinstance(raw['dataset'], list):
            return [plan.dataset for plan in plans]
        return plans[0].dataset

    @classmethod
    def interpret(
        cls,
        section: Any,
        issues:  IssueCollector,
        path:    str = 'dataset',
    ) -> List[DatasetPlan]:
        """
        Check the 'dataset' section value; return one DatasetPlan per entry.

        Never reads data: params are checked against the constructor
        signature, subjects against SUBJECTS, and an entry without problems
        is then instantiated so the constructor's own checks run; that
        instance is the one build() returns, and its specs (known without
        data) let callers check model shapes. Problems are appended to
        issues; entries with problems are still returned (dataset None) so
        the caller can keep checking other sections.
        """
        AutoDiscoveryRegistry.discover()
        entries: List[Tuple[str, Any]] = (
            [(join_path(path, i), item) for i, item in enumerate(section)]
            if isinstance(section, list) else [(path, section)]
        )
        if isinstance(section, list) and not section:
            issues.error(path, 'invalid_value', 'The dataset list is empty.')
        return [DatasetPlan(entry, cls._check_entry(entry, entry_path, issues)) for entry_path, entry in entries]

    # ── per-entry checks ─────────────────────────────────────────────────────

    @staticmethod
    def _check_entry(entry: Any, path: str, issues: IssueCollector) -> Optional[BaseDataset]:
        if not is_class_spec(entry):
            issues.error(path, 'invalid_type',
                         f'A dataset entry must be a mapping {{DatasetClass: {{params}}}}, got {spec_shape(entry)}.')
            return None
        class_name, args = next(iter(entry.items()))
        args       = args or {}
        entry_path = join_path(path, class_name)
        n_before   = len(issues.issues)
        klass      = ObjectChecker(issues).check_instance(class_name, args, entry_path, categories=[Category.DATASET])
        if klass is None or not isinstance(args, dict):
            return None
        check_subjects(klass, args, entry_path, issues)
        if any(i.severity == 'error' for i in issues.issues[n_before:]):
            return None
        return check_construction(klass, args, entry_path, issues)


# ── helpers ──────────────────────────────────────────────────────────────────

def _format_ids(ids: Sequence[int]) -> str:
    ids = sorted(ids)
    if ids and ids == list(range(ids[0], ids[-1] + 1)):
        return f'{ids[0]}-{ids[-1]}'
    return ', '.join(str(i) for i in ids)


def check_subjects(klass: type, args: Dict[str, Any], path: str, issues: IssueCollector) -> None:
    """Every requested subject must be in the dataset's SUBJECTS."""
    subjects = args.get('subjects')
    if not isinstance(subjects, (list, tuple)):
        return
    if not subjects:
        issues.error(join_path(path, 'subjects'), 'invalid_value', 'The subjects list is empty.')
        return
    valid = available_subjects(klass)
    if valid is None:
        return
    for i, subject in enumerate(subjects):
        if isinstance(subject, int) and not isinstance(subject, bool) and subject not in valid:
            issues.error(join_path(join_path(path, 'subjects'), i), 'invalid_value',
                         f'Subject {subject} does not exist in {klass.__name__} (valid: {_format_ids(list(valid))}).')


def available_subjects(klass: type) -> Optional[FrozenSet[int]]:
    """Subject ids the dataset can load (its SUBJECTS constant); None for synthetic data."""
    return frozenset(klass.SUBJECTS) if klass.SUBJECTS is not None else None


def check_construction(klass: type, args: Dict[str, Any], path: str, issues: IssueCollector) -> Optional[BaseDataset]:
    """Instantiate the dataset (constructors read no data); report what its own checks reject."""
    try:
        return klass(**args)
    except Exception as e:  # noqa: BLE001 - any constructor failure is a config problem to report
        issues.error(path, 'invalid_value', f'{klass.__name__} rejects these parameters: {e}')
        return None
