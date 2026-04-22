
from typing import Callable, Dict


class Registry:
    def __init__(self) -> None:
        self._items: Dict[str, Callable] = {}

    def register(self, name: str, factory: Callable) -> None:
        self._items[name] = factory

    def build(self, name: str, **kwargs):
        if name not in self._items:
            raise KeyError(f"未注册组件: {name}")
        return self._items[name](**kwargs)


detector_registry = Registry()
decoder_registry = Registry()
