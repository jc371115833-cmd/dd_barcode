
from typing import Callable, Dict


class Registry:
    """
    【组件注册中心】(注册表模式)
    
    这是实现“插件化”架构的核心工具。
    想象它是一个“技工中介所”：
    1. 技工（比如 yolo、zxing）来到这里登记自己的名字和联系方式 (register)。
    2. 当大管家 Orchestrator 需要某个技工干活时，只要报名字，中介所就会把这个技工找来并实例化 (build)。
    
    这样做的好处是：Orchestrator 代码里不需要写死 `from yolo import YoloDetector`，
    以后如果想加一个新的检测器（比如 opencv_detector），只要把它注册进来就行，不用改核心代码。
    """
    def __init__(self) -> None:
        # 这个字典就是“中介所的登记本”，格式是：{"组件名字": "怎么造这个组件的工厂函数"}
        self._items: Dict[str, Callable] = {}

    def register(self, name: str, factory: Callable) -> None:
        """
        登记组件（注册插件）。
        
        Args:
            name: 组件的名字（比如 "yolo"）
            factory: 制造这个组件的函数（通常是一个 lambda 表达式或者类名）
        """
        self._items[name] = factory

    def build(self, name: str, **kwargs):
        """
        根据名字，把组件造出来并返回。
        
        Args:
            name: 配置文件里写的组件名字（比如 "yolo"）
            **kwargs: 传给这个组件的配置参数
            
        Returns:
            造好的组件实例（比如 YoloDetector 对象）
        """
        if name not in self._items:
            raise KeyError(f"未注册组件: {name}。请检查拼写，或者确认是否已在 cli.py 中注册。")
        # 找到登记的工厂函数，把参数塞进去，造出对象并返回
        return self._items[name](**kwargs)


# ---------------------------------------------------------
# 全局注册表实例
# ---------------------------------------------------------

# 专门用来登记“检测器(找框)”的注册表
detector_registry = Registry()

# 专门用来登记“解码器(读字)”的注册表
decoder_registry = Registry()
