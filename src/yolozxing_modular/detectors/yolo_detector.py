
from typing import Any, Dict, List

from yolozxing_modular.core.entities import Detection


class YoloDetector:
    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        self.params = params or {}

    def detect(self, image: Any, context: Dict[str, Any]) -> List[Detection]:
        return []
