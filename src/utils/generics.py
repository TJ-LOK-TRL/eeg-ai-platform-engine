# src/utils/generics.py
from typing import Type, get_args, get_origin

def get_generic_arg(cls, index: int = 0) -> Type:
    """
    Extract the concrete type argument from a generic class declaration.
    """
    for base in getattr(cls, '__orig_bases__', []):
        origin = get_origin(base)
        if origin is None:
            continue

        args = get_args(base)
        if args and index < len(args):
            return args[index]
        
    raise TypeError(
        f'{cls.__name__} has no generic type argument at index {index}. '
        f'Did you declare: class {cls.__name__}(SomeClass[YourArgClass])?'
    )