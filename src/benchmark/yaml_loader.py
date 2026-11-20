# src/benchmark/yaml_loader.py
"""
BenchmarkYamlLoader: builds a BenchmarkConfig from a benchmark YAML.

YAML format (name, evaluation, datasets and models are required):

    name: mi_benchmark
    output_dir: reports/benchmark/mi
    seeds: [42, 43]
    skip_errors: true
    verbose: 1
    parallel: {gpu_ids: [0, 1], cpu_workers: 4}

    evaluation:                          # one protocol for every (dataset, model) pair
      IntraSubjectKFoldEvaluator: {n_splits: 5}

    datasets:
      - name: BCICompIV2a                # reports and cache
        dataset:
          BCICompIV2a: {subjects: [1, 2]}
        preprocessing:                   # as in an experiment: trials, and optionally split
          trials:
            on_recordings: [{SelectChannels: {types: [eeg]}}, {ToMicrovolts: {}}]
            epoching: {EventEpoching: {}}

    models:
      - name: EEGNet
        resource: gpu                    # the GPU pool when running in parallel (default cpu)
        model:                           # raw spec of any IModel, with $specs
          NNWrapper: {...}
        split: [{SlidingWindowAugmentation: {window_size: 500}}]   # after each dataset's split
        datasets: [BCICompIV2a]          # only these datasets (default: all)

Each section is read by the loader an experiment uses for it. interpret() collects every issue,
then checks every (dataset, model) pair without reading data: the specs the model would receive,
the blocks of every FragmentModel traced on them, and the model built for them on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.benchmark.config import BenchmarkConfig, DatasetEntry, ModelEntry
from src.benchmark.parallel_config import ParallelConfig, ResourceKind
from src.datasets.yaml.loader import DatasetPlan, DatasetYamlLoader
from src.evaluation.yaml.loader import EvaluationConfig, EvaluationYamlLoader
from src.experiments.experiment import model_input_specs
from src.experiments.yaml.loader import reject_get_data_params
from src.experiments.yaml.model_loader import ModelPlan, ModelYamlLoader
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.preprocessing.yaml.loader import PreprocessingConfig, PreprocessingPlan, PreprocessingYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import (
    IssueCollector,
    ValidationReport,
    did_you_mean,
    join_path,
    yaml_type_name,
)
from src.utils.io import load_yaml

TOP_KEYS     = ('name', 'output_dir', 'seeds', 'skip_errors', 'verbose', 'parallel', 'evaluation', 'datasets', 'models')
DATASET_KEYS = ('name', 'dataset', 'preprocessing')
MODEL_KEYS   = ('name', 'model', 'resource', 'split', 'datasets')
PARALLEL_KEYS = ('gpu_ids', 'cpu_workers')


@dataclass
class DatasetEntryPlan:
    name:          str
    dataset:       Optional[DatasetPlan]
    preprocessing: Optional[PreprocessingPlan]


@dataclass
class ModelEntryPlan:
    name:        str
    model:       Optional[ModelPlan]
    resource:    ResourceKind
    split_specs: List[Any]
    datasets:    Optional[List[str]]


@dataclass
class BenchmarkPlan:
    """What a benchmark YAML describes, before anything is built."""
    raw:        Dict[str, Any]                 = field(default_factory=dict)
    evaluation: Optional[EvaluationConfig]     = None
    datasets:   List[DatasetEntryPlan]         = field(default_factory=list)
    models:     List[ModelEntryPlan]           = field(default_factory=list)


def validate_benchmark_config(raw: Any) -> ValidationReport:
    """Check a benchmark config (already-loaded YAML dict) without loading data; never raises for its problems."""
    issues = IssueCollector()
    BenchmarkYamlLoader.interpret(raw, issues)
    return issues.report()


class BenchmarkYamlLoader:

    @classmethod
    def load(cls, path_or_dict: Union[str, Path, dict]) -> BenchmarkConfig:
        """Raises ConfigValidationError listing every problem if the YAML is invalid."""
        AutoDiscoveryRegistry.discover()
        raw    = load_yaml(path_or_dict, 'Benchmark YAML')
        issues = IssueCollector()
        plan   = cls.interpret(raw, issues)
        issues.report().raise_if_errors('Invalid benchmark YAML')
        return cls.from_plan(plan)

    @classmethod
    def interpret(cls, raw: Any, issues: IssueCollector) -> BenchmarkPlan:
        """Check every section, then the shapes of every (dataset, model) pair; collect every issue."""
        AutoDiscoveryRegistry.discover()
        if not isinstance(raw, dict):
            issues.error('', 'invalid_type', f'A benchmark config must be a mapping of sections, got {yaml_type_name(raw)}.')
            return BenchmarkPlan()
        for key in raw:
            if key not in TOP_KEYS:
                issues.error(str(key), 'unknown_section',
                             f'Unknown section {key!r}. Expected: {", ".join(TOP_KEYS)}.{did_you_mean(str(key), TOP_KEYS)}')
        for key in ('name', 'evaluation', 'datasets', 'models'):
            if key not in raw:
                issues.error(key, 'missing_section', f'Missing required section {key!r}.')
        cls._check_settings(raw, issues)

        plan = BenchmarkPlan(raw=raw)
        if 'evaluation' in raw:
            plan.evaluation = cls._interpret_evaluation(raw['evaluation'], issues)
        if 'datasets' in raw:
            plan.datasets = cls._interpret_list(raw['datasets'], 'datasets', DATASET_KEYS, cls._interpret_dataset, issues)
        if 'models' in raw:
            plan.models = cls._interpret_list(raw['models'], 'models', MODEL_KEYS, cls._interpret_model, issues)
        cls._check_restrictions(plan, issues)
        if plan.evaluation is not None:
            for i, model in enumerate(plan.models):
                if model.model is not None:
                    ModelYamlLoader.check_validation(model.model, plan.evaluation.holds_out_validation(), issues,
                                                     join_path(join_path('models', i), 'model'))

        if not issues.has_errors:
            cls._check_shapes(plan, issues)
        return plan

    @classmethod
    def from_plan(cls, plan: BenchmarkPlan) -> BenchmarkConfig:
        """Build the BenchmarkConfig of an interpreted (error-free) plan."""
        raw = plan.raw
        parallel = raw.get('parallel')
        return BenchmarkConfig(
            name=        raw['name'],
            datasets=    [DatasetEntry(name=d.name, dataset=d.dataset.dataset,
                                       preprocessing=PreprocessingYamlLoader.from_plan(d.preprocessing))
                          for d in plan.datasets],
            models=      [ModelEntry(name=m.name, model=ModelYamlLoader.factory(m.model), resource=m.resource,
                                     split=PreprocessingYamlLoader.build_split(m.split_specs), datasets=m.datasets)
                          for m in plan.models],
            evaluation=  plan.evaluation,
            seeds=       list(raw.get('seeds', [42])),
            parallel=    ParallelConfig(gpu_ids=list(parallel.get('gpu_ids') or []),
                                        cpu_workers=parallel.get('cpu_workers', 1)) if parallel is not None else None,
            output_dir=  raw.get('output_dir', 'reports/benchmark'),
            skip_errors= raw.get('skip_errors', True),
            verbose=     raw.get('verbose', 1),
        )

    # ── sections ─────────────────────────────────────────────────────────────

    @staticmethod
    def _check_settings(raw: Dict[str, Any], issues: IssueCollector) -> None:
        def _int_list(value: Any) -> bool:
            return isinstance(value, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in value)

        if 'name' in raw and (not isinstance(raw['name'], str) or not raw['name']):
            issues.error('name', 'invalid_type', f'name must be a non-empty string, got {yaml_type_name(raw["name"])}.')
        if 'output_dir' in raw and not isinstance(raw['output_dir'], str):
            issues.error('output_dir', 'invalid_type', f'output_dir must be a string, got {yaml_type_name(raw["output_dir"])}.')
        if 'seeds' in raw and (not _int_list(raw['seeds']) or not raw['seeds']):
            issues.error('seeds', 'invalid_type', 'seeds must be a non-empty list of integers.')
        if 'skip_errors' in raw and not isinstance(raw['skip_errors'], bool):
            issues.error('skip_errors', 'invalid_type', 'skip_errors must be true or false.')
        if 'verbose' in raw and raw['verbose'] not in (0, 1, 2):
            issues.error('verbose', 'invalid_value', 'verbose must be 0, 1 or 2.')
        parallel = raw.get('parallel')
        if parallel is None:
            return
        if not isinstance(parallel, dict):
            issues.error('parallel', 'invalid_type', f'parallel must be a mapping, got {yaml_type_name(parallel)}.')
            return
        for key in parallel:
            if key not in PARALLEL_KEYS:
                issues.error(join_path('parallel', str(key)), 'unknown_param',
                             f'Unknown parallel setting {key!r}. Expected: {", ".join(PARALLEL_KEYS)}.')
        if 'gpu_ids' in parallel and not _int_list(parallel['gpu_ids'] or []):
            issues.error('parallel.gpu_ids', 'invalid_type', 'gpu_ids must be a list of integers.')
        workers = parallel.get('cpu_workers', 1)
        if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
            issues.error('parallel.cpu_workers', 'invalid_value', 'cpu_workers must be an integer of at least 1.')

    @staticmethod
    def _interpret_evaluation(section: Any, issues: IssueCollector) -> Optional[EvaluationConfig]:
        if isinstance(section, list):
            issues.error('evaluation', 'invalid_type',
                         f'A benchmark evaluates every pair with one protocol, got a list of {len(section)}.')
            return None
        configs = EvaluationYamlLoader.interpret(section, issues)
        return configs[0] if configs else None

    @staticmethod
    def _interpret_list(section: Any, key: str, allowed: tuple, interpret_item, issues: IssueCollector) -> list:
        if not isinstance(section, list) or not section:
            issues.error(key, 'invalid_type', f'{key} must be a non-empty list, got {yaml_type_name(section)}.')
            return []
        plans, names = [], set()
        for i, item in enumerate(section):
            path = join_path(key, i)
            if not isinstance(item, dict):
                issues.error(path, 'invalid_type', f'Each entry of {key} must be a mapping, got {yaml_type_name(item)}.')
                continue
            for k in item:
                if k not in allowed:
                    issues.error(join_path(path, str(k)), 'unknown_section',
                                 f'Unknown key {k!r}. Expected: {", ".join(allowed)}.{did_you_mean(str(k), allowed)}')
            name = item.get('name')
            if not isinstance(name, str) or not name:
                issues.error(join_path(path, 'name'), 'missing_param', f'Each entry of {key} needs a name.')
                continue
            if name in names:
                issues.error(join_path(path, 'name'), 'invalid_value', f'The name {name!r} is used twice in {key}.')
            names.add(name)
            plans.append(interpret_item(item, path, issues))
        return plans

    @staticmethod
    def _interpret_dataset(item: Dict[str, Any], path: str, issues: IssueCollector) -> DatasetEntryPlan:
        dataset = None
        if 'dataset' not in item:
            issues.error(join_path(path, 'dataset'), 'missing_section', "Missing 'dataset'.")
        else:
            dataset_path = join_path(path, 'dataset')
            plans = DatasetYamlLoader.interpret(item['dataset'], issues, dataset_path)
            if isinstance(item['dataset'], list):
                issues.error(dataset_path, 'invalid_type', 'Each entry of datasets holds a single dataset.')
            else:
                reject_get_data_params(item['dataset'], issues, dataset_path)
                dataset = plans[0] if plans else None
        preprocessing = None
        if 'preprocessing' not in item:
            issues.error(join_path(path, 'preprocessing'), 'missing_section',
                         "Missing 'preprocessing': at least the epoching that cuts the trials.")
        else:
            preprocessing = PreprocessingYamlLoader.interpret(item['preprocessing'], issues, join_path(path, 'preprocessing'))
        return DatasetEntryPlan(name=item['name'], dataset=dataset, preprocessing=preprocessing)

    @staticmethod
    def _interpret_model(item: Dict[str, Any], path: str, issues: IssueCollector) -> ModelEntryPlan:
        model = None
        if 'model' not in item:
            issues.error(join_path(path, 'model'), 'missing_section', "Missing 'model'.")
        else:
            model = ModelYamlLoader.interpret(item['model'], issues, join_path(path, 'model'))
        resource = ResourceKind.CPU
        if 'resource' in item:
            if item['resource'] in [kind.value for kind in ResourceKind]:
                resource = ResourceKind(item['resource'])
            else:
                issues.error(join_path(path, 'resource'), 'invalid_value',
                             f"resource must be 'cpu' or 'gpu', got {item['resource']!r}.")
        datasets = item.get('datasets')
        if datasets is not None and (not isinstance(datasets, list) or not all(isinstance(d, str) for d in datasets)):
            issues.error(join_path(path, 'datasets'), 'invalid_type', 'datasets must be a list of dataset names.')
            datasets = None
        split = PreprocessingYamlLoader.interpret_split(item.get('split'), issues, join_path(path, 'split'))
        return ModelEntryPlan(name=item['name'], model=model, resource=resource, split_specs=split, datasets=datasets)

    @staticmethod
    def _check_restrictions(plan: BenchmarkPlan, issues: IssueCollector) -> None:
        names = [d.name for d in plan.datasets]
        for i, model in enumerate(plan.models):
            for name in model.datasets or []:
                if name not in names:
                    issues.error(join_path(join_path('models', i), 'datasets'), 'invalid_value',
                                 f'No dataset is named {name!r}.{did_you_mean(name, names)}')

    @staticmethod
    def _check_shapes(plan: BenchmarkPlan, issues: IssueCollector) -> None:
        """For every (dataset, model) pair: the specs the model receives, its blocks traced, and the model built."""
        checked = set()
        for i, entry in enumerate(plan.datasets):
            preprocessing = PreprocessingYamlLoader.from_plan(entry.preprocessing, issues=issues,
                                                              path=join_path(join_path('datasets', i), 'preprocessing'))
            if preprocessing is None:
                continue
            for j, model in enumerate(plan.models):
                if model.datasets is not None and entry.name not in model.datasets:
                    continue
                model_split = PreprocessingYamlLoader.build_split(model.split_specs)
                split = preprocessing.split if model_split is None else (
                    model_split if preprocessing.split is None else SplitPipeline([preprocessing.split, model_split]))
                try:
                    specs = model_input_specs(entry.dataset.dataset, PreprocessingConfig(trials=preprocessing.trials, split=split))
                except Exception as e:  # noqa: BLE001
                    issues.error(join_path(join_path('datasets', i), 'preprocessing'), 'shape_mismatch',
                                 f'The preprocessing cannot be applied to the recordings of {entry.name}: {e}')
                    break
                if specs.n_channels <= 0:
                    issues.error(join_path(join_path('datasets', i), 'preprocessing'), 'shape_mismatch',
                                 f'The preprocessing of {entry.name} leaves {specs.n_channels} channels.')
                    break
                key = (j, specs.n_channels, specs.n_classes, specs.n_times, specs.sfreq)
                if key in checked:               # same model, same specs: already checked on another dataset
                    continue
                checked.add(key)
                model_path = join_path(join_path('models', j), 'model')
                n_before = len(issues.issues)
                ModelYamlLoader.trace_shapes(model.model, specs, issues, model_path)
                if len(issues.issues) == n_before:
                    ModelYamlLoader.check_construction(model.model, specs, issues, model_path)
                issues.issues[n_before:] = [replace(issue, message=f'On {entry.name} ({specs}): {issue.message}')
                                            for issue in issues.issues[n_before:]]
