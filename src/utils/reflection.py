import importlib
import pkgutil
import re
import dataclasses
from typing import Type, Dict, Any, get_type_hints, TypeVar

T = TypeVar('T')

def get_hparams_cls_from_model(model_cls: Type) -> Type:
    """
    Extract HParams type from model __init__ type hints.
    Example: EEGEncoderModel.__init__(self, specs, hparams: EEGEncoderHParams)
             → returns EEGEncoderHParams
    """
    hints = get_type_hints(model_cls.__init__)
    hparams_type = hints.get('hparams')
    if hparams_type is None:
        raise ValueError(
            f'{model_cls.__name__} has no "hparams" type hint in __init__. '
            f'Add: def __init__(self, specs: DataSpecs, hparams: YourHParams)'
        )
    return hparams_type


def discover_nn_subclasses(base_cls: Type, package_root: str) -> Dict[str, Type]:
    """
    Discover all subclasses of base_cls by walking package_root.
    Imports every module to trigger class registration, then collects
    all recursive subclasses of base_cls.

    Args:
        base_cls:     Base class to search subclasses of (e.g. BaseNN)
        package_root: Dot-separated package path (e.g. 'src.models')

    Returns:
        Dict mapping class name → class, e.g. {'EEGEncoderModel': EEGEncoderModel}
    """
    root_module = importlib.import_module(package_root)
    root_path   = root_module.__path__

    for importer, modname, ispkg in pkgutil.walk_packages(
        path=root_path,
        prefix=package_root + '.',
        onerror=lambda x: None,
    ):
        try:
            importlib.import_module(modname)
        except Exception:
            pass

    def _all_subclasses(cls: Type) -> Dict[str, Type]:
        result = {}
        for sub in cls.__subclasses__():
            result[sub.__name__] = sub
            result.update(_all_subclasses(sub))
        return result

    return _all_subclasses(base_cls)


def fill_dataclass_from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
    """
    Instantiate a dataclass from a dict, ignoring unknown keys
    and coercing types automatically based on field type hints.

    Args:
        cls:  Dataclass class
        data: Dict of field values (may contain extra keys — ignored)

    Returns:
        Instantiated dataclass
    """
    if not dataclasses.is_dataclass(cls):
        raise ValueError(f'{cls} is not a dataclass')

    hints   = get_type_hints(cls)
    kwargs  = {}

    for field in dataclasses.fields(cls):
        if field.name not in data:
            continue  # use dataclass default

        val      = data[field.name]
        expected = hints.get(field.name)

        try:
            if expected in (bool, 'bool'):
                kwargs[field.name] = bool(val)
            elif expected in (int, 'int'):
                kwargs[field.name] = int(val)
            elif expected in (float, 'float'):
                kwargs[field.name] = float(val)
            else:
                kwargs[field.name] = val
        except (TypeError, ValueError):
            kwargs[field.name] = val

    return cls(**kwargs)


def get_dataclass_field_types(cls: Type) -> Dict[str, Type]:
    """Return {field_name: type} for a dataclass."""
    if not dataclasses.is_dataclass(cls):
        raise ValueError(f'{cls} is not a dataclass')
    return get_type_hints(cls)


def snake_to_pascal(s: str) -> str:
    """Ex: 'eeg_encoder' -> 'EegEncoder'"""
    return ''.join(w.capitalize() for w in s.split('_'))


def pascal_to_snake(s: str) -> str:
    """
    Convert PascalCase to snake_case, handling acronyms and digits correctly.
    'EEGEncoderModel' → 'eeg_encoder_model'
    'CNN1DModel'      → 'cnn1d_model'
    'GRUModel'        → 'gru_model'
    """
    import re
    # acronym followed by capitalised word: 'EEGEncoder' → 'EEG_Encoder'
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', s)
    # lowercase/digit followed by uppercase: 'encoder_M' → 'encoder_m'
    s = re.sub(r'([a-z])([A-Z])', r'\1_\2', s)
    # digit followed by uppercase letter: '1D' → '1_d' — we DON'T want this
    # so we only split on letter→uppercase, not digit→uppercase
    return s.lower()