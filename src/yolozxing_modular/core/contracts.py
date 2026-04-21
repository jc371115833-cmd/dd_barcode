
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .entities import DecodeResult, Detection


class Detector(ABC):
    @abstractmethod
    def detect(self, image: Any, context: Dict[str, Any]) -> List[Detection]:
        raise NotImplementedError


class Decoder(ABC):
    @abstractmethod
    def decode(self, image: Any, rois: Optional[List[Detection]], context: Dict[str, Any]) -> List[DecodeResult]:
        raise NotImplementedError
