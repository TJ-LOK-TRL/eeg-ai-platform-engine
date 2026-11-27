# EEG-AI platform engine

The experiment engine of the [EEG-AI platform](https://github.com/TJ-LOK-TRL/eeg-ai-platform), frozen
at the version used in the paper *Experiências de Descodificação de EEG como Especificações
Explícitas: uma Plataforma Web e uma Auditoria de Dez Resultados Publicados* (CIAWI 2026). It is
published so that the paper's results can be reproduced, and it is not developed here.

The engine runs an experiment written as an explicit spec (dataset, trial windows, preprocessing,
features or network, training procedure, evaluation protocol). The platform's visual editor
compiles each experiment to such a spec. The scripts that produce every number in the paper, and
the results they wrote (each with this repository's commit), are in the platform's repository,
under `paper/experiments/`.

## Install

Python 3.10. Install PyTorch for your CUDA first, then the pinned requirements and the engine:

    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
    pip install -e .

The package imports as `src`, e.g. `from src.experiments.yaml.loader import ExperimentYamlLoader`.

## Data

- Motor imagery datasets (BCI Competition IV 2a and the other MOABB datasets) are downloaded by
  MOABB into `MNE_DATA` on first use.
- Imagined and inner speech datasets are downloaded from their authors' pages. Copy
  `.env.example` to `.env` and point each `DATASET_*_PATH` at its folder.
- Inner Speech (Nieto et al. 2022): the paper reads the `unfiltered_1024` derivative, built from
  the raw BDF files by `scripts/build_inner_speech_raw_derivative.py`; it is stored next to the
  official derivative, in `<DATASET_INNER_SPEECH_PATH>_raw_1024`.

## Layout

    src/datasets         datasets, trial windows and the recording pipeline
    src/preprocessing    preprocessing steps
    src/models           feature encoders, selectors, classifiers, neural architectures and blocks
    src/training         trainers and training procedures
    src/evaluation       evaluation protocols (k-fold, session splits, seeded repetitions)
    src/experiments      the experiment spec: YAML loaders and the experiment runner
    src/registry         the classes a spec may name, and how a spec becomes objects
    src/benchmark        experiments over a matrix of datasets and models
    configs/             example specs, used by the tests
    scripts/             dataset derivatives and data checks
    tests/               unit tests

## Tests

Copy `.env.example` to `.env` first: some tests read its dataset variables, though only the
tests marked `slow` need the datasets themselves.

    python -m pytest -m "not slow" tests

## License

MIT, see `LICENSE`.

## Citation

See `CITATION.cff`, or the DOI on Zenodo.
