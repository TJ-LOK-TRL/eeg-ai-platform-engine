from typing import Type, Dict, List


_CALLBACK_REGISTRY: Dict[str, Type] = {}


def register_callback(cls):
    """
    Class decorator. Reads cls.name (ClassVar declared in the class body)
    and registers it. Does not inject anything - name must already exist on the class.
    """
    if not hasattr(cls, 'name'):
        raise TypeError(
            f"{cls.__name__} must declare a ClassVar 'name' before using @register_callback."
        )
    key = cls.name
    if key in _CALLBACK_REGISTRY:
        raise ValueError(
            f"Callback name {key!r} is already registered by {_CALLBACK_REGISTRY[key].__name__}."
        )
    _CALLBACK_REGISTRY[key] = cls
    return cls


def get_callback_class(name: str) -> Type:
    if name not in _CALLBACK_REGISTRY:
        raise KeyError(
            f"Unknown callback {name!r}. Registered: {list(_CALLBACK_REGISTRY.keys())}"
        )
    return _CALLBACK_REGISTRY[name]


def list_callbacks() -> List[str]:
    return list(_CALLBACK_REGISTRY.keys())
