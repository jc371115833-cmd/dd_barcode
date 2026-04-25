"""核心抽象契约定义。"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .entities import DecodeResult, Detection


class Detector(ABC):
    """检测器接口。

    所有检测器都应实现 `detect()`，输入图像并返回检测结果列表。
    """

    @abstractmethod
    def detect(self, image: Any, context: Dict[str, Any]) -> List[Detection]:
        """执行检测。

        Args:
            image: 输入图像，通常为 `numpy.ndarray`。
            context: 运行上下文字典。

        Returns:
            检测结果列表。

        Raises:
            NotImplementedError: 子类未实现时抛出。
        """

        raise NotImplementedError


class Decoder(ABC):
    """解码器接口。

    所有解码器都应实现 `decode()`，输入图像和候选 ROI，返回解码结果列表。
    """

    @abstractmethod
    def decode(
        self,
        image: Any,
        rois: Optional[List[Detection]],
        context: Dict[str, Any],
    ) -> List[DecodeResult]:
        """执行解码。

        Args:
            image: 输入图像，通常为 `numpy.ndarray`。
            rois: 候选检测框列表；为 `None` 时表示全图解码。
            context: 运行上下文字典。

        Returns:
            解码结果列表。

        Raises:
            NotImplementedError: 子类未实现时抛出。
        """

        raise NotImplementedError
