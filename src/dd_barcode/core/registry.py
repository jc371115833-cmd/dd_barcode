"""插件注册中心。"""

from typing import Callable, Dict


class Registry:
    """通用注册中心，实现松耦合的插件化装配。"""

    def __init__(self) -> None:
        self._items: Dict[str, Callable] = {}

    def register(self, name: str, factory: Callable) -> None:
        """注册组件工厂。

        Args:
            name: 组件名称。
            factory: 组件工厂函数或可调用对象。

        Returns:
            None。
        """

        self._items[name] = factory

    def build(self, name: str, **kwargs):
        """根据名称实例化已注册组件。

        Args:
            name: 已注册的组件名称。
            **kwargs: 传给工厂函数的关键字参数。

        Returns:
            构造后的组件实例。

        Raises:
            KeyError: 指定组件未注册时抛出。
        """

        if name not in self._items:
            raise KeyError(
                f"未注册组件: {name}。请检查拼写，或者确认是否已在 cli.py 中注册。"
            )
        return self._items[name](**kwargs)


detector_registry = Registry()
decoder_registry = Registry()
