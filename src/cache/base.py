# src/cache/base.py
"""
Shared abstractions for the cache layer.

Cacheable — protocol that any cached result type must implement.
CacheEntry — generic wrapper stored on disk (metadata + payload).
"""

from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable


@runtime_checkable
class Cacheable(Protocol):
    """
    Protocol for objects that can be stored in a cache.

    Any result type passed to ContentAddressedCache or LabeledCache must
    implement these two methods. Using a Protocol (rather than an ABC) means
    existing dataclasses do not need to inherit from anything — duck typing
    is sufficient.
    """

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dictionary."""
        ...

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Cacheable:
        """Deserialise from a dictionary produced by to_dict."""
        ...