"""Name -> factory registries so robots, HALs, controllers and command sources are
selected purely from configuration."""

from __future__ import annotations

import importlib
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[..., T]] = {}
        # Lazily imported "name -> module path" entries keep optional deps optional.
        self._lazy: dict[str, str] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def deco(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories and self._factories[name] is not factory:
                raise KeyError(f"{self.kind} '{name}' registered twice")
            self._factories[name] = factory
            return factory

        return deco

    def register_lazy(self, name: str, module: str) -> None:
        self._lazy[name] = module

    def get(self, name: str) -> Callable[..., T]:
        if name not in self._factories and name in self._lazy:
            importlib.import_module(self._lazy[name])
        if name not in self._factories:
            known = sorted(set(self._factories) | set(self._lazy))
            raise KeyError(f"unknown {self.kind} '{name}'; known: {known}")
        return self._factories[name]

    def create(self, name: str, *args: Any, **kwargs: Any) -> T:
        return self.get(name)(*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(set(self._factories) | set(self._lazy))
